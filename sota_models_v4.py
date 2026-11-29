import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from einops import rearrange

# =========================================================
# REFINED MOTION-AWARE POSITIONAL ENCODING
# =========================================================
class MotionAwareOSTrackPosEnc(nn.Module):
    def __init__(self, embed_dim, T, H, W):
        super().__init__()
        self.pos_t = nn.Parameter(torch.zeros(1, T, 1, 1, embed_dim))
        self.pos_h = nn.Parameter(torch.zeros(1, 1, H, 1, embed_dim))
        self.pos_w = nn.Parameter(torch.zeros(1, 1, 1, W, embed_dim))
        self.motion = nn.Parameter(torch.zeros(1, T, 1, 1, embed_dim))

        nn.init.trunc_normal_(self.pos_t, std=0.02)
        nn.init.trunc_normal_(self.pos_h, std=0.02)
        nn.init.trunc_normal_(self.pos_w, std=0.02)
        nn.init.trunc_normal_(self.motion, std=0.02)

    def forward(self, x):
        B, T, H, W, D = x.shape
        # Broadcasting handles the expansion
        pos = self.pos_t[:, :T] + self.pos_h[:, :H] + self.pos_w[:, :W]
        return x + pos + self.motion[:, :T]

# =========================================================
# REFINED 3D TOKEN EMBEDDER
# =========================================================
class Track3DTokenEmbedder(nn.Module):
    def __init__(self, embed_dim=768):
        super().__init__()
        # Template: (B, 1, 3, 192, 192) -> grid 24x24
        self.template_patch = nn.Conv3d(3, embed_dim, kernel_size=(1, 8, 8), stride=(1, 8, 8))
        
        # Search: (B, 4, 3, 384, 384) -> with kernel 2, stride 1, produces 3 temporal steps
        self.search_patch = nn.Conv3d(3, embed_dim, kernel_size=(2, 8, 8), stride=(1, 8, 8))

        self.template_pos = MotionAwareOSTrackPosEnc(embed_dim, T=1, H=24, W=24)
        self.search_pos = MotionAwareOSTrackPosEnc(embed_dim, T=3, H=48, W=48)

        self.template_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.search_type_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.template_type_embed, std=0.02)
        nn.init.trunc_normal_(self.search_type_embed, std=0.02)

    def encode_template(self, x):
        x = x.permute(0, 2, 1, 3, 4) # B C T H W
        x = self.template_patch(x).permute(0, 2, 3, 4, 1) # B T H W D
        x = self.template_pos(x)
        x = rearrange(x, 'b t h w d -> b (t h w) d')
        x = x + self.template_type_embed

        return x

    def encode_search(self, x):
        x = x.permute(0, 2, 1, 3, 4)
        x = self.search_patch(x).permute(0, 2, 3, 4, 1) # T will be 3
        x = self.search_pos(x)
        x = rearrange(x, 'b t h w d -> b (t h w) d')
        x = x + self.search_type_embed

        return x

    def forward(self, template, search):
        return self.encode_template(template), self.encode_search(search)

# =========================================================
# FULL TRACKER WITH CONVOLUTIONAL HEADS
# =========================================================
class FullTracker(nn.Module):
    def __init__(self, embedder, dim=768, search_size=384, patch_size=8):
        super().__init__()
        
        # 1. Load Backbone
        self.backbone = timm.create_model('vit_base_patch8_224.dino', pretrained=True, num_classes=0)
        
        # 2. Selective Unfreezing: Unfreeze last 4 blocks for adaptation
        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in self.backbone.blocks[-4:]:
            for p in blk.parameters():
                p.requires_grad = True
        
        self.embedder = embedder
        self.feat_sz = search_size // patch_size # 48
        self.tokens_per_frame = self.feat_sz * self.feat_sz

        # 3. Convolutional OSTrack Heads (maintain spatial context better than Linear)
        def make_head(out_channels):
            return nn.Sequential(
                nn.Conv2d(dim, dim, kernel_size=3, padding=1),
                nn.GroupNorm(32, dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(dim, out_channels, kernel_size=1)
            )

        self.score_head = make_head(1)
        self.box_head = make_head(4)
       
    def forward(self, template, search):
        # z: (B, 576, D), x: (B, 3*2304, D)
        z, x = self.embedder(template, search)
        
        tokens = torch.cat([z, x], dim=1) 

        # Forward through Transformer blocks
        for blk in self.backbone.blocks:
            tokens = blk(tokens)
        tokens = self.backbone.norm(tokens)
        
        # Extract the tokens for the LATEST search frame (the last 2304 tokens)
        target_tokens = tokens[:, -self.tokens_per_frame:] 
        
        # Reshape to 2D for Conv Heads
        target_feat = rearrange(target_tokens, 'b (h w) d -> b d h w', h=self.feat_sz, w=self.feat_sz)

        # Generate maps
        score_map = torch.sigmoid(self.score_head(target_feat))
        box_map = torch.sigmoid(self.box_head(target_feat))
        
       
        return score_map, box_map

    import torch

@torch.no_grad()
def predict_best_bbox(score_map, bbox_map):
    """
    Extracts the single most confident bounding box from the model's outputs.
    
    Args:
        score_map (torch.Tensor): Peak tracking confidence scores, shape [B, 1, H, W]
        bbox_map (torch.Tensor): Predicted normalized boxes (cx, cy, w, h), shape [B, 4, H, W]
        
    Returns:
        tuple: 
            - best_boxes (torch.Tensor): Normalized coordinates [B, 4] ready for scaling
            - max_scores (torch.Tensor): The confidence score values [B] for each batch item
    """
    B, _, H, W = score_map.shape
    device = score_map.device
    
    # 1. Flatten the spatial grid to 1D [B, H * W] to easily run argmax
    flat_scores = score_map.view(B, -1)
    
    # 2. Find the index holding the maximum confidence value for each batch item
    max_scores, best_indices = torch.max(flat_scores, dim=1) # Shapes: [B], [B]
    
    # 3. Translate the 1D index back into absolute 2D Grid coordinates (Row and Column)
    # Using floor-division for the row (y) and modulo arithmetic for the column (x)
    ys = torch.div(best_indices, W, rounding_mode='trunc') # [B]
    xs = best_indices % W                                  # [B]
    
    # 4. Extract the box parameters located at those specific coordinates
    # We use batch-wise integer indexing to pull the 4-channel slice at [batch, :, y, x]
    batch_indices = torch.arange(B, device=device)
    best_boxes = bbox_map[batch_indices, :, ys, xs] # Shape: [B, 4]
    
    # 5. Numerical safety clamp to keep predicted dimensions bounded inside the image frame
    best_boxes = best_boxes.clamp(0.0, 1.0)
    
    return best_boxes, max_scores
    
class TrackerLoss(nn.Module):

    def __init__(
        self,
        feat_sz=48,
        cls_weight=1.0,
        l1_weight=5.0,
        giou_weight=2.0,
        sigma=2.0,
    ):
        super().__init__()

        self.feat_sz = feat_sz
        self.cls_weight = cls_weight
        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        self.sigma = sigma

    # =====================================================
    # GAUSSIAN SCORE TARGET (CLASSIFICATION PRIOR)
    # =====================================================
    def build_score_target(self, gt_boxes, device):
        B = gt_boxes.shape[0]
        H = W = self.feat_sz

        target = torch.zeros(B, 1, H, W, device=device)

        # Map the normalized global center coordinate [0, 1] to the [H, W] grid space
        gx = gt_boxes[:, 0] * W
        gy = gt_boxes[:, 1] * H

        yy, xx = torch.meshgrid(
            torch.arange(H, device=device),
            torch.arange(W, device=device),
            indexing='ij'
        )

        xx = xx.float()[None] # [1, H, W]
        yy = yy.float()[None] # [1, H, W]

        gx = gx[:, None, None] # [B, 1, 1]
        gy = gy[:, None, None] # [B, 1, 1]

        dist2 = (xx - gx)**2 + (yy - gy)**2

        target[:, 0] = torch.exp(-dist2 / (2 * self.sigma * self.sigma))
        return target

    # =====================================================
    # BOX TARGET MAP (BROADCAST OVER ALL PIXELS)
    # =====================================================
    def build_bbox_target(self, gt_boxes):
        # Broadcasts the global [B, 4] normalized box across the entire [B, 4, H, W] spatial map
        return gt_boxes[:, :, None, None].expand(-1, -1, self.feat_sz, self.feat_sz)

    # =====================================================
    # CXCYWH -> XYXY (NORMALIZED INDEPENDENT CORNER DECODING)
    # =====================================================
    def cxcywh_to_xyxy(self, box):
        cx = box[..., 0]
        cy = box[..., 1]
        w  = box[..., 2].clamp(min=1e-6) # Numerical guard against collapsed width
        h  = box[..., 3].clamp(min=1e-6) # Numerical guard against collapsed height

        x1 = cx - 0.5 * w
        y1 = cy - 0.5 * h
        x2 = cx + 0.5 * w
        y2 = cy + 0.5 * h

        return torch.stack([x1, y1, x2, y2], dim=-1)

    # =====================================================
    # GIOU LOSS (RETURNS UN-AVERAGED SPATIAL MAP)
    # =====================================================
    def giou_loss(self, pred, target):
        pred = self.cxcywh_to_xyxy(pred)
        target = self.cxcywh_to_xyxy(target)

        px1, py1, px2, py2 = pred.unbind(-1)
        gx1, gy1, gx2, gy2 = target.unbind(-1)

        # Intersection geometry
        ix1 = torch.maximum(px1, gx1)
        iy1 = torch.maximum(py1, gy1)
        ix2 = torch.minimum(px2, gx2)
        iy2 = torch.minimum(py2, gy2)

        inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)

        area_p = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
        area_g = (gx2 - gx1).clamp(min=0) * (gy2 - gy1).clamp(min=0)

        union = area_p + area_g - inter + 1e-6
        iou = inter / union

        # Enclosing small bounding box geometry
        cx1 = torch.minimum(px1, gx1)
        cy1 = torch.minimum(py1, gy1)
        cx2 = torch.maximum(px2, gx2)
        cy2 = torch.maximum(py2, gy2)

        area_c = (cx2 - cx1).clamp(min=0) * (cy2 - cy1).clamp(min=0) + 1e-6
        giou = iou - ((area_c - union) / area_c)

        # Returns raw loss array [B, H, W] for element-wise soft-weight masking
        return 1.0 - giou

    # =====================================================
    # FORWARD PASS
    # =====================================================
    def forward(self, score_map, bbox_map, gt_boxes):
        """
        score_map:   [B, 1, H, W] activated track scores
        bbox_map:    [B, 4, H, W] directly predicted normalized global cx,cy,w,h in [0,1]
        gt_boxes:    [B, 4]       ground-truth normalized global cx,cy,w,h in [0,1]
        """
        device = score_map.device

        # 1. Create dense targets
        score_target = self.build_score_target(gt_boxes, device) # [B, 1, H, W]
        bbox_target = self.build_bbox_target(gt_boxes)           # [B, 4, H, W]

        # 2. Score Map Classification Loss
        score_map_safe = score_map.clamp(min=1e-4, max=1.0 - 1e-4)
        cls_loss = F.binary_cross_entropy(score_map_safe, score_target)

        # Extract soft spatial weights from the Gaussian score targets [B, H, W]
        weight = score_target.detach().squeeze(1)

        # 3. Gaussian-Weighted L1 Loss
        l1_loss = F.smooth_l1_loss(bbox_map, bbox_target, reduction='none') # [B, 4, H, W]
        l1_loss = (l1_loss * weight.unsqueeze(1)).mean()

        # 4. Gaussian-Weighted GIoU Loss
        pred_boxes = bbox_map.permute(0, 2, 3, 1)                    # [B, H, W, 4]
        gt_expand = gt_boxes[:, None, None, :].expand_as(pred_boxes) # [B, H, W, 4]

        # Calculate coordinate error over all spatial pixels [B, H, W]
        raw_giou_loss = self.giou_loss(pred_boxes, gt_expand)
        
        # Zero-out the influence of background predictions using the Gaussian prior
        giou_loss = (raw_giou_loss * weight).mean()

        # 5. Combined Optimization Loss
        total_loss = 5*(
            (self.cls_weight * cls_loss) +
            (self.l1_weight * l1_loss) +
            (self.giou_weight * giou_loss)
        )

        return {
            total_loss, cls_loss, l1_loss, giou_loss
        }