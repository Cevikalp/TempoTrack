import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


def compute_iou_single(box1, box2):

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])

    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    inter = max(0, x2-x1) * max(0, y2-y1)

    area1 = (
        (box1[2]-box1[0]) *
        (box1[3]-box1[1])
    )

    area2 = (
        (box2[2]-box2[0]) *
        (box2[3]-box2[1])
    )

    union = area1 + area2 - inter

    return inter / (union + 1e-6)

def generate_negative_boxes(target_boxes, num_neg=5, min_iou=0.0, max_iou=0.25):

    target_boxes = box_cxcywh_to_xyxy(target_boxes)

    B = target_boxes.shape[0]

    neg_boxes_all = []

    for b in range(B):

        x1, y1, x2, y2 = target_boxes[b]

        w = x2 - x1
        h = y2 - y1

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5

        sample_boxes = []

        tries = 0

        while len(sample_boxes) < num_neg:

            tries += 1

            if tries > 100:
                break

            dx = (torch.rand(1).item() - 0.5) * w * 2.0
            dy = (torch.rand(1).item() - 0.5) * h * 2.0

            scale = 0.8 + 0.4 * torch.rand(1).item()

            nw = w * scale
            nh = h * scale

            ncx = cx + dx
            ncy = cy + dy

            nx1 = ncx - nw * 0.5
            ny1 = ncy - nh * 0.5

            nx2 = ncx + nw * 0.5
            ny2 = ncy + nh * 0.5

            neg_box = torch.tensor(
                [nx1, ny1, nx2, ny2],
                device=target_boxes.device
            )

            neg_box = neg_box.clamp(0, 1)

            iou = compute_iou_single(
                neg_box,
                target_boxes[b]
            )

            if min_iou < iou < max_iou:
                sample_boxes.append(neg_box)

        # fallback padding
        while len(sample_boxes) < num_neg:
            sample_boxes.append(target_boxes[b].clone())

        sample_boxes = torch.stack(sample_boxes)

        neg_boxes_all.append(sample_boxes)

    neg_boxes_all = torch.stack(neg_boxes_all)

    return neg_boxes_all


class ConditionalDecoderLayerLast(nn.Module):
    def __init__(self, d_model=256, nhead=8, dim_feedforward=2048, dropout=0.1):
        super().__init__()

        # Self / Cross attention
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        self.cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        # FFN
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.dropout = nn.Dropout(dropout)

        # Norms
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        # Multi-frequency positional encoding
        self.register_buffer("freq_bands", torch.linspace(1, 10, 10))
        
        self.ref_point_proj = nn.Sequential(
            nn.Linear(40, d_model),  # 10 freq * 2 (sin/cos) * 2 (x,y) = 40
            nn.GELU(),
            nn.Linear(d_model, d_model)
        )

        # Positional encoding scale - initialized to 1.0 for proper spatial awareness
        self.query_pos_scale = nn.Parameter(torch.tensor(1.0))

    def encode_reference_points(self, ref_points):
        """
        Multi-frequency sine/cosine positional encoding for reference points
        ref_points: [B, Q, 2]
        Returns: [B, Q, 40]
        """
        B, Q, _ = ref_points.shape
        
        # Scale reference points by frequency bands
        # ref_points: [B, Q, 2] -> [B, Q, 1, 2]
        # freq_bands: [10] -> [1, 1, 10, 1]
        ref_scaled = ref_points.unsqueeze(2) * self.freq_bands.view(1, 1, -1, 1) * 2 * math.pi
        
        # Generate sine and cosine features
        sin_features = torch.sin(ref_scaled)  # [B, Q, 10, 2]
        cos_features = torch.cos(ref_scaled)  # [B, Q, 10, 2]
        
        # Concatenate and flatten
        pos = torch.cat([sin_features, cos_features], dim=-1)  # [B, Q, 10, 4]
        pos = pos.view(B, Q, -1)  # [B, Q, 40]
        
        return pos

    def forward(self, tgt, memory, ref_points, memory_pos, attn_mask=None):
        """
        tgt: [B, Q, D]
        memory: [B, N, D]
        ref_points: [B, Q, 2]
        memory_pos: [B, N, D]
        """

        # ---------------------------------------------------------
        # 1. Query positional encoding (multi-frequency)
        # ---------------------------------------------------------
        pos_features = self.encode_reference_points(ref_points)
        query_pos = self.ref_point_proj(pos_features)
        query_pos = self.query_pos_scale * query_pos

        # ---------------------------------------------------------
        # 2. SELF-ATTENTION
        # ---------------------------------------------------------
        q = tgt
        k = tgt
        v = tgt

        tgt2 = self.self_attn(q, k, v)[0]
        tgt = self.norm1(tgt + self.dropout1(tgt2))

        # ---------------------------------------------------------
        # 3. CROSS-ATTENTION (with positional encoding)
        # ---------------------------------------------------------
        q = tgt + query_pos
        k = memory + memory_pos
        v = memory

      #  tgt2 = self.cross_attn(q, k, v)[0]
        tgt2 = self.cross_attn(
            query=q, 
            key=k, 
            value=v, 
            attn_mask=attn_mask  # <--- Added mask parameter here
        )[0]
        tgt = self.norm2(tgt + self.dropout2(tgt2))

        # ---------------------------------------------------------
        # 4. FFN
        # ---------------------------------------------------------
        tgt2 = self.linear2(
            self.dropout(F.gelu(self.linear1(tgt)))
        )

        tgt = self.norm3(tgt + self.dropout3(tgt2))

        return tgt

# =========================================================
# MAIN TRACKER
# =========================================================

class IdentityAwareTrackerLast(nn.Module):

    """
    Identity-aware DETR tracker with:
    1. Template foreground token selection
    2. Identity embeddings
    3. Contrastive learning support
    4. Distractor-aware training
    """

    def __init__(
        self,
        vit_name='vit_base_patch8_224.dino',
        num_queries=17,
        num_decoder_layers=4,
        num_heads=8,
        id_dim=256,
        fg_temp=2.0  # [FIX] Added temperature parameter for template pooling
    ):

        super().__init__()

        # =====================================================
        # BACKBONE
        # =====================================================

        self.backbone = timm.create_model(
            vit_name,
            pretrained=True,
            num_classes=0
        )

        self.backbone.reset_classifier(0)

        self.backbone.patch_embed.strict_img_size = False
        self.backbone.patch_embed.dynamic_img_pad = True

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]

        # freeze backbone initially
        # 2. Selective Unfreezing: Unfreeze last 4 blocks for adaptation
        for p in self.backbone.parameters():
            p.requires_grad = False
      #  for blk in self.backbone.blocks[-4:]:
       #     for p in blk.parameters():
        #        p.requires_grad = True
        
        # [FIX] Store temperature for softmax to prevent attention collapse
        self.fg_temp = fg_temp
       
        self.num_bg_queries = num_queries - 1
        self.num_queries = 1 + self.num_bg_queries


        # =====================================================
        # QUERIES
        # =====================================================
      
        # Content Embeddings
        self.target_content_embed = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.bg_content_embed = nn.Parameter(torch.randn(1, self.num_bg_queries, self.embed_dim))

         # ---- Create Spatial Reference Grid Buffers
        grid_size = 4
        xs = torch.linspace(0.1, 0.9, grid_size)
        ys = torch.linspace(0.1, 0.9, grid_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        bg_grid = torch.stack([xx, yy], dim=-1).view(-1, 2)

        target_center_coord = torch.tensor([[0.5, 0.5]])
        full_coordinate_grid = torch.cat([target_center_coord, bg_grid], dim=0)
        self.register_buffer("reference_points", full_coordinate_grid)

        # =====================================================
        # TYPE EMBEDDINGS
        # =====================================================

        self.template_type_embed = nn.Parameter(
            torch.randn(1, 1, self.embed_dim)
        )

        self.search_type_embed = nn.Parameter(
            torch.randn(1, 1, self.embed_dim)
        )

      
        # =====================================================
        # TEMPLATE FOREGROUND HEAD
        # =====================================================

        self.template_fg_head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, 1)
        )

        # =====================================================
        # IDENTITY PROJECTION HEAD (SHARED)
        # =====================================================
        
        # [FIX] Replaced separate template_id_proj and query_id_proj with a SINGLE shared head.
        # This is critical for contrastive learning so positive pairs are mapped to the same space.
        self.id_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, id_dim)
        )

        # =====================================================
        # DECODER
        # =====================================================

         # ---- Stack Sequential Reference-Point Driven Decoder Layers
        self.decoder_layers_custom = nn.ModuleList([
            ConditionalDecoderLayerLast(
                d_model=self.embed_dim,
                nhead=num_heads
            ) for _ in range(num_decoder_layers)
        ])

       

        # =====================================================
        # BBOX HEAD
        # =====================================================

        self.bbox_offset_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, 2)  # [delta_cx, delta_cy]
            ) for _ in range(num_decoder_layers)
        ])

        self.bbox_size_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, 2)  # [w, h]
            ) for _ in range(num_decoder_layers)
        ])


      
        # =====================================================
        # VISIBILITY HEAD
        # =====================================================

        self.score_head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, 1)
        )

    # =========================================================
    # POSITION ENCODING INTERPOLATION
    # =========================================================

    def interpolate_pos_encoding(self, x, H, W):
        pos_embed = self.backbone.pos_embed
        cls_pos_embed = pos_embed[:, :1]
        patch_pos_embed = pos_embed[:, 1:]
        dim = patch_pos_embed.shape[-1]
        orig_size = int(math.sqrt(patch_pos_embed.shape[1]))

        new_h = H // self.patch_size
        new_w = W // self.patch_size

        patch_pos_embed = patch_pos_embed.reshape(1, orig_size, orig_size, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
        
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(new_h, new_w),
            mode='bicubic',
            align_corners=False
        )
        
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1)
        patch_pos_embed = patch_pos_embed.reshape(1, new_h * new_w, dim)
        
        pos_embed = torch.cat([cls_pos_embed, patch_pos_embed], dim=1)
        return pos_embed

    # =========================================================
    # TOKEN EXTRACTION
    # =========================================================

    def extract_tokens(self, x):
        B, C, H, W = x.shape
        x = self.backbone.patch_embed(x)
        
        cls_token = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        
        pos_embed = self.interpolate_pos_encoding(x, H, W)
        x = x + pos_embed
        x = self.backbone.pos_drop(x)
        
        for blk in self.backbone.blocks:
            x = blk(x)
            
        x = self.backbone.norm(x)
        return x

    # =========================================================
    # TEMPLATE POOLING
    # =========================================================

    
    
    def pool_template_tokens(self, template_tokens):
        spatial_tokens = template_tokens[:, 1:]
        fg_logits = self.template_fg_head(spatial_tokens)
        fg_weights = F.softmax(fg_logits, dim=1)
        pooled = (spatial_tokens * fg_weights).sum(dim=1, keepdim=True)
        return pooled

    # =========================================================
    # REGION TOKEN POOLING (For Distractor Embeddings)
    # =========================================================

    def pool_region_tokens(self, tokens, boxes, H, W):
        """
        tokens: (B,N,D)
        boxes: (B,K,4) normalized xyxy
        """
        B, N, D = tokens.shape
        spatial_tokens = tokens[:, 1:]
        
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        spatial_tokens = spatial_tokens.reshape(B, grid_h, grid_w, D)
        
        pooled = []
        for b in range(B):
            sample_embs = []
            for box in boxes[b]:
                x1, y1, x2, y2 = box
                
                px1 = max(int(x1 * grid_w), 0)
                py1 = max(int(y1 * grid_h), 0)
                px2 = min(int(x2 * grid_w), grid_w - 1)
                py2 = min(int(y2 * grid_h), grid_h - 1)
                
                region = spatial_tokens[b, py1:py2+1, px1:px2+1]
                
                if region.numel() == 0:
                    # [FIX] Add small random noise instead of exact zeros.
                    # If we use exact zeros, the linear layer maps them all to the exact same bias vector,
                    # creating duplicate negatives that ruin the contrastive loss gradients.
                    emb = torch.randn(D, device=tokens.device) * 0.01
                else:
                    emb = region.mean(dim=(0, 1))
                    
                sample_embs.append(emb)
                
            sample_embs = torch.stack(sample_embs)
            pooled.append(sample_embs)
            
        pooled = torch.stack(pooled)
        return pooled

    # =========================================================
    # FORWARD
    # =========================================================

    def forward(self, template, search, training = True):
        """
        template: (B,3,H,W)
        search: (B,2,3,H,W)
        distractor_boxes: (B,K,4) normalized xyxy
        """
        template = template.squeeze(1)
        search = search.squeeze(1)
        B = template.shape[0]

        # =====================================================
        # TEMPLATE TOKENS
        # =====================================================
        z = self.extract_tokens(template)
        z = z + self.template_type_embed
        z_pos = self.interpolate_pos_encoding(z, template.shape[-2], template.shape[-1])

        # TEMPLATE FEATURE & EMBEDDING
        # =====================================================
        template_feat = self.pool_template_tokens(z)
            
        # =====================================================
        # DETR QUERIES & DECODER
        # =====================================================
        
        # Assemble the base Content queries
        tgt_target = self.target_content_embed.expand(B, -1, -1) + template_feat
        tgt_bg = self.bg_content_embed.expand(B, -1, -1)
        #hs = torch.cat([tgt_target, tgt_bg], dim=1)
           
        if training == True:
            # =====================================================
            # SEARCH TOKENS
            # =====================================================
            #all_search_tokens = []
            T = search.shape[1]

           # x_all = []
            x_prev = self.extract_tokens( search[:, 0])
            x_prev_tokens = x_prev + self.search_type_embed
            #x_all.append( x_prev_tokens)

            x_current = self.extract_tokens( search[:, 0])
            x_current_tokens = x_current + self.search_type_embed
            #x_all.append( x_current_tokens)
            x_pos = self.interpolate_pos_encoding(x_current_tokens, search.shape[-2], search.shape[-1])
           
   
            memory_pos = torch.cat([z_pos, x_pos, x_pos], dim=1)
            query_embs = []
            pred_boxes = []
            pred_scores = []

            for i in range(T):

                intermediate_ref_points = []
                intermediate_boxes = []
                 # Initialize reference points
                batch_ref_points = self.reference_points.unsqueeze(0).expand(B, -1, -1)
                hs = torch.cat([tgt_target, tgt_bg], dim=1)
                if i==0:
                    x_i = x_prev_tokens
                    memory = torch.cat([z, x_i, x_i], dim=1)
                else:
                    memory = torch.cat([z, x_prev_tokens, x_current_tokens], dim=1)

                # 4. Sequential Decoder with ITERATIVE reference point updates
                for layer_idx, layer in enumerate(self.decoder_layers_custom):
                    # Run decoder layer
                    hs = layer(
                        tgt=hs,
                        memory=memory,
                        ref_points=batch_ref_points,
                        memory_pos=memory_pos
                    )

                    # Predict box offsets from current hidden states
                    raw_offsets = self.bbox_offset_heads[layer_idx](hs)  # [B, Q, 2]
                    raw_sizes = self.bbox_size_heads[layer_idx](hs)  # [B, Q, 2]

                    # Update reference points for NEXT layer (iterative refinement)
                    # Use tanh to allow both positive and negative offsets
                    new_ref_points = batch_ref_points + raw_offsets.tanh() * 0.5
                    
                    # Clamp to valid range [0, 1]
                    batch_ref_points = new_ref_points.clamp(0, 1)

                    # Store intermediate predictions
                    intermediate_ref_points.append(batch_ref_points.clone())
                    
                    # Construct intermediate box predictions
                    pred_boxes_layer = torch.zeros(B, self.num_queries, 4, device=hs.device)
                    pred_boxes_layer[..., 0:2] = batch_ref_points
                    pred_boxes_layer[..., 2:4] = raw_sizes.sigmoid()
                    intermediate_boxes.append(pred_boxes_layer)

                # 5. Final predictions from last decoder layer
                pred_boxes.append(intermediate_boxes[-1])


            
                # =====================================================
                # QUERY EMBEDDINGS
                # =====================================================
                
                # [FIX] Use the SHARED id_proj head
                query_embs.append(self.id_proj(hs))
            # query_emb = F.normalize(query_emb, dim=-1)

                # =====================================================
                # VISIBILITY SCORE
                # =====================================================
                pred_scores_t = self.score_head(hs)
                pred_scores.append(pred_scores_t.sigmoid())

        else:
            x_test_prev = self.extract_tokens( search[:, 0])
            x_test_tokens_prev = x_test_prev + self.search_type_embed
            x_pos = self.interpolate_pos_encoding(x_test_tokens_prev, search.shape[-2], search.shape[-1])
            x_test_current = self.extract_tokens( search[:, 1])
            x_test_tokens_current = x_test_current + self.search_type_embed

           
            intermediate_ref_points = []
            intermediate_boxes = []
            batch_ref_points = self.reference_points.unsqueeze(0).expand(B, -1, -1)
            hs = torch.cat([tgt_target, tgt_bg], dim=1)
            memory = torch.cat([z, x_test_tokens_prev, x_test_tokens_current], dim=1)
            memory_pos = torch.cat([z_pos, x_pos, x_pos], dim=1)

            # 4. Sequential Decoder with ITERATIVE reference point updates
            for layer_idx, layer in enumerate(self.decoder_layers_custom):
                # Run decoder layer
                hs = layer(
                    tgt=hs,
                    memory=memory,
                    ref_points=batch_ref_points,
                    memory_pos=memory_pos
                )

                # Predict box offsets from current hidden states
                raw_offsets = self.bbox_offset_heads[layer_idx](hs)  # [B, Q, 2]
                raw_sizes = self.bbox_size_heads[layer_idx](hs)  # [B, Q, 2]

                # Update reference points for NEXT layer (iterative refinement)
                # Use tanh to allow both positive and negative offsets
                new_ref_points = batch_ref_points + raw_offsets.tanh() * 0.5
                
                # Clamp to valid range [0, 1]
                batch_ref_points = new_ref_points.clamp(0, 1)

                # Store intermediate predictions
                intermediate_ref_points.append(batch_ref_points.clone())
                
                # Construct intermediate box predictions
                pred_boxes_layer = torch.zeros(B, self.num_queries, 4, device=hs.device)
                pred_boxes_layer[..., 0:2] = batch_ref_points
                pred_boxes_layer[..., 2:4] = raw_sizes.sigmoid()
                intermediate_boxes.append(pred_boxes_layer)

                # 5. Final predictions from last decoder layer
            pred_boxes = intermediate_boxes[-1]

        
            # =====================================================
            # QUERY EMBEDDINGS
            # =====================================================
            
            # [FIX] Use the SHARED id_proj head
            query_embs = self.id_proj(hs)


        return {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "query_emb": query_embs
        }


class TemplateCrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()

        self.attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, template_feats):
        """
        query:          [B, N_q, D]
        template_feats: [B, 4, N_t, D]
        """

        B, T, N, D = template_feats.shape

        memory = template_feats.reshape(B, T * N, D)  # flatten

        attn_out, _ = self.attn(query, memory, memory, need_weights=False)

        query = self.norm(query + self.dropout(attn_out))

        return query

# =========================================================
# MAIN TRACKER
# =========================================================

class IdentityAwareTrackerNew(nn.Module):

    """
    Identity-aware DETR tracker with:
    1. Template foreground token selection
    2. Identity embeddings
    3. Contrastive learning support
    4. Distractor-aware training
    """

    def __init__(
        self,
        vit_name='vit_base_patch8_224.dino',
        num_queries=17,
        num_decoder_layers=4,
        num_heads=8,
        id_dim=256,
        fg_temp=2.0  # [FIX] Added temperature parameter for template pooling
    ):

        super().__init__()

        # =====================================================
        # BACKBONE
        # =====================================================

        self.backbone = timm.create_model(
            vit_name,
            pretrained=True,
            num_classes=0
        )

        self.backbone.reset_classifier(0)

        self.backbone.patch_embed.strict_img_size = False
        self.backbone.patch_embed.dynamic_img_pad = True

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]

        # freeze backbone initially
        # 2. Selective Unfreezing: Unfreeze last 4 blocks for adaptation
        for p in self.backbone.parameters():
            p.requires_grad = False
      #  for blk in self.backbone.blocks[-4:]:
       #     for p in blk.parameters():
        #        p.requires_grad = True
        
              
        self.num_bg_queries = num_queries - 1
        self.num_queries = 1 + self.num_bg_queries

         # Content Embeddings
        self.target_content_embed = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.bg_content_embed = nn.Parameter(torch.randn(1, self.num_bg_queries, self.embed_dim))

        # ---- Create Spatial Reference Grid Buffers
        grid_size = int(math.sqrt(self.num_bg_queries))  # 16
        xs = torch.linspace(0.1, 0.9, grid_size)
        ys = torch.linspace(0.1, 0.9, grid_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        bg_grid = torch.stack([xx, yy], dim=-1).view(-1, 2)

        target_center_coord = torch.tensor([[0.5, 0.5]])
        full_coordinate_grid = torch.cat([target_center_coord, bg_grid], dim=0)
        self.register_buffer("reference_points", full_coordinate_grid)

        # ---- Custom Domain/Crop Tags
        self.template_type_embed = nn.Parameter(torch.randn(1, 4, 1, self.embed_dim))
        self.search_type_embed = nn.Parameter(torch.randn(1, 2, self.embed_dim))

        self.num_template_scales = 4
        self.template_scale_embed = nn.Parameter(
            torch.randn(1, self.num_template_scales, 1, self.embed_dim) * 0.02
        )

     
        # =====================================================
        # TEMPLATE FOREGROUND HEAD
        # =====================================================
        self.template_cross_attn = TemplateCrossAttention(
            dim=self.embed_dim,
            num_heads=num_heads
        )
        # =====================================================
        # IDENTITY PROJECTION HEAD (SHARED)
        # =====================================================
        
        # [FIX] Replaced separate template_id_proj and query_id_proj with a SINGLE shared head.
        # This is critical for contrastive learning so positive pairs are mapped to the same space.
        self.id_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, id_dim)
        )

        # =====================================================
        # DECODER
        # =====================================================

         # ---- Stack Sequential Reference-Point Driven Decoder Layers
        self.decoder_layers_custom = nn.ModuleList([
            ConditionalDecoderLayerLast(
                d_model=self.embed_dim,
                nhead=num_heads
            ) for _ in range(num_decoder_layers)
        ])

        # =====================================================
        # BBOX HEAD
        # =====================================================

        self.bbox_offset_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, 2)  # [delta_cx, delta_cy]
            ) for _ in range(num_decoder_layers)
        ])

        self.bbox_size_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, 2)  # [w, h]
            ) for _ in range(num_decoder_layers)
        ])


      
        # =====================================================
        # VISIBILITY HEAD
        # =====================================================

        self.score_head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, 1)
        )

    # =========================================================
    # POSITION ENCODING INTERPOLATION
    # =========================================================

    def interpolate_pos_encoding(self, x, H, W):
        pos_embed = self.backbone.pos_embed
        cls_pos_embed = pos_embed[:, :1]
        patch_pos_embed = pos_embed[:, 1:]
        dim = patch_pos_embed.shape[-1]
        orig_size = int(math.sqrt(patch_pos_embed.shape[1]))

        new_h = H // self.patch_size
        new_w = W // self.patch_size

        patch_pos_embed = patch_pos_embed.reshape(1, orig_size, orig_size, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
        
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(new_h, new_w),
            mode='bicubic',
            align_corners=False
        )
        
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1)
        patch_pos_embed = patch_pos_embed.reshape(1, new_h * new_w, dim)
        
        pos_embed = torch.cat([cls_pos_embed, patch_pos_embed], dim=1)
        return pos_embed

    # =========================================================
    # TOKEN EXTRACTION
    # =========================================================

    def extract_tokens(self, x):
        B, C, H, W = x.shape
        x = self.backbone.patch_embed(x)
        
        cls_token = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        
        pos_embed = self.interpolate_pos_encoding(x, H, W)
        x = x + pos_embed
        x = self.backbone.pos_drop(x)
        
        for blk in self.backbone.blocks:
            x = blk(x)
            
        x = self.backbone.norm(x)
        return x, pos_embed

    # =========================================================
    # TEMPLATE POOLING
    # =========================================================

    def add_noise_to_gt_boxes(self, gt_boxes, center_noise_scale=0.015, size_noise_scale=0.015):
           
        # Clone to avoid altering the original tensor in-place
        noisy_boxes = gt_boxes.clone()

        cx, cy, w, h = (
            noisy_boxes[..., 0],
            noisy_boxes[..., 1],
            noisy_boxes[..., 2],
            noisy_boxes[..., 3],
        )

        # 1. Add Center Noise (Scaled by the object's actual width and height)
        # Generates a random value between -1 and 1, then scales it
        noise_cx = (torch.rand_like(cx) * 2 - 1) * (w * center_noise_scale)
        noise_cy = (torch.rand_like(cy) * 2 - 1) * (h * center_noise_scale)

        noisy_cx = cx + noise_cx
        noisy_cy = cy + noise_cy

        # 2. Add Size Noise (Multiplicative scaling so sizes stay proportional)
        # Generates a scaling factor, e.g., if scale=0.05, factor is between 0.95 and 1.05
        scale_w = 1.0 + (torch.rand_like(w) * 2 - 1) * size_noise_scale
        scale_h = 1.0 + (torch.rand_like(h) * 2 - 1) * size_noise_scale

        noisy_w = w * scale_w
        noisy_h = h * scale_h

        # 3. Guardrails & Clamping
        # Ensure sizes don't shrink to zero or negative numbers
        noisy_w = torch.clamp(noisy_w, min=0.01, max=1.0)
        noisy_h = torch.clamp(noisy_h, min=0.01, max=1.0)

        # Ensure centers don't fly off the image boundary
        noisy_cx = torch.clamp(noisy_cx, min=0.0, max=1.0)
        noisy_cy = torch.clamp(noisy_cy, min=0.0, max=1.0)

        # Re-stack into [B, 4] structure
        return torch.stack([noisy_cx, noisy_cy, noisy_w, noisy_h], dim=-1)
    
    def pool_template_tokens(self, template_tokens):
        spatial_tokens = template_tokens[:, 1:]
        fg_logits = self.template_fg_head(spatial_tokens)
        fg_weights = F.softmax(fg_logits, dim=1)
        pooled = (spatial_tokens * fg_weights).sum(dim=1, keepdim=True)
        return pooled

    # =========================================================
    # REGION TOKEN POOLING (For Distractor Embeddings)
    # =========================================================

    def pool_region_tokens(self, tokens, boxes, H, W):
        """
        tokens: (B,N,D)
        boxes: (B,K,4) normalized xyxy
        """
        B, N, D = tokens.shape
        spatial_tokens = tokens[:, 1:]
        
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        spatial_tokens = spatial_tokens.reshape(B, grid_h, grid_w, D)
        
        pooled = []
        for b in range(B):
            sample_embs = []
            for box in boxes[b]:
                x1, y1, x2, y2 = box
                
                px1 = max(int(x1 * grid_w), 0)
                py1 = max(int(y1 * grid_h), 0)
                px2 = min(int(x2 * grid_w), grid_w - 1)
                py2 = min(int(y2 * grid_h), grid_h - 1)
                
                region = spatial_tokens[b, py1:py2+1, px1:px2+1]
                
                if region.numel() == 0:
                    # [FIX] Add small random noise instead of exact zeros.
                    # If we use exact zeros, the linear layer maps them all to the exact same bias vector,
                    # creating duplicate negatives that ruin the contrastive loss gradients.
                    emb = torch.randn(D, device=tokens.device) * 0.01
                else:
                    emb = region.mean(dim=(0, 1))
                    
                sample_embs.append(emb)
                
            sample_embs = torch.stack(sample_embs)
            pooled.append(sample_embs)
            
        pooled = torch.stack(pooled)
        return pooled

    # =========================================================
    # FORWARD
    # =========================================================

    def forward(self, template, search, gt_boxes):
        """
        template: (B,4,3,H,W)
        search: (B,1,3,H,W)
        distractor_boxes: (B,K,4) normalized xyxy
        """
             
        B = template.shape[0]

        # 1. Process Template Token Array
        ztokens_all = []
        z_pos_all = []

        for i in range(4):
            template_i = template[:, i]
            z_i, z_i_pos = self.extract_tokens(template_i)
            z_i = z_i + self.template_type_embed[:, i] 
            z_i = z_i + self.template_scale_embed[:, i]
            ztokens_all.append(z_i)
            
            # Each independent crop receives an identical layout track
            z_pos_all.append(z_i_pos)


        # =====================================================
        # SEARCH TOKENS
        # =====================================================
        x_tokens = []
        T = search.shape[1] # currently 1
        
        for t in range(T):
            x_t = search[:, t]
            tokens_t, x_pos = self.extract_tokens(x_t)
            tokens_t = tokens_t + self.search_type_embed[:, t]
            x_tokens.append(tokens_t)
           
       
        memory_pos = torch.cat(z_pos_all + [x_pos], dim=1)
        
        # =====================================================
        # MEMORY
        # =====================================================
        memory = torch.cat(ztokens_all + x_tokens, dim=1)

        # =====================================================
        # TEMPLATE FEATURE & EMBEDDING
        # =====================================================
         # 1. Prepare target queries
        tgt_target = self.target_content_embed.expand(B, -1, -1)
        # shape: [B, Q, D]

        template_feats = torch.stack(ztokens_all, dim=1)
        # 2. Cross-attend to multiple templates
        tgt_target = self.template_cross_attn(
            query=tgt_target,
            template_feats=template_feats
        )
        # =====================================================
        # DETR QUERIES & DECODER
        # =====================================================
        
        # Assemble the base Content queries
        tgt_bg = self.bg_content_embed.expand(B, -1, -1)
        hs = torch.cat([tgt_target, tgt_bg], dim=1)
      
        # Initialize reference points with ground truth and added noise for robustness during training
        noisy_gt_boxes = self.add_noise_to_gt_boxes(gt_boxes, center_noise_scale=0.035, size_noise_scale=0.035)
        batch_ref_points_mem = self.reference_points.unsqueeze(0).expand(B, -1, -1)
        batch_ref_points = batch_ref_points_mem.clone()
        batch_ref_points [:,0] = noisy_gt_boxes[:,0:2]
      
        num_template_tokens = ztokens_all[0].shape[1] * 4
        num_search_tokens = x_tokens[0].shape[1] 
        total_memory_tokens = num_template_tokens + num_search_tokens

        # Create an attention mask of shape [Num_Queries, Total_Memory_Tokens]
        # False means "allowed to attend", True means "blocked from attending"
        attn_mask = torch.zeros((self.num_queries, total_memory_tokens), device=hs.device).bool()

        # Block Background Queries (index 1 to 36) from looking at Template Tokens
        # Leave Target Query (index 0) completely False so it can see everything
        attn_mask[1:, :num_template_tokens] = True
              
        # Store intermediate predictions for iterative refinement
        intermediate_ref_points = []
        intermediate_boxes = []

        # 4. Sequential Decoder with ITERATIVE reference point updates
        for layer_idx, layer in enumerate(self.decoder_layers_custom):
            # Run decoder layer
            hs = layer(
                tgt=hs,
                memory=memory,
                ref_points=batch_ref_points,
                memory_pos=memory_pos,
                attn_mask=attn_mask
            )

            # Predict box offsets from current hidden states
            raw_offsets = self.bbox_offset_heads[layer_idx](hs)  # [B, Q, 2]
            raw_sizes = self.bbox_size_heads[layer_idx](hs)  # [B, Q, 2]

            # Update reference points for NEXT layer (iterative refinement)
            # Use tanh to allow both positive and negative offsets
            new_ref_points = batch_ref_points + raw_offsets.tanh() * 0.5
            
            # Clamp to valid range [0, 1]
            batch_ref_points = new_ref_points.clamp(0, 1)

            # Store intermediate predictions
            intermediate_ref_points.append(batch_ref_points.clone())
            
            # Construct intermediate box predictions
            pred_boxes_layer = torch.zeros(B, self.num_queries, 4, device=hs.device)
            pred_boxes_layer[..., 0:2] = batch_ref_points
            pred_boxes_layer[..., 2:4] = raw_sizes.sigmoid()
            intermediate_boxes.append(pred_boxes_layer)

        # 5. Final predictions from last decoder layer
        pred_boxes = intermediate_boxes[-1]

        # =====================================================
        # QUERY EMBEDDINGS
        # =====================================================
        
        # [FIX] Use the SHARED id_proj head
        query_embs = self.id_proj(hs)
       # query_emb = F.normalize(query_emb, dim=-1)

        # =====================================================
        # VISIBILITY SCORE
        # =====================================================
        pred_scores = self.score_head(hs)
        pred_scores = pred_scores.sigmoid()

       

        return {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "query_emb": query_embs.detach()
        }



class IdentityAwareTrackerOriginal(nn.Module):

    """
    Identity-aware DETR tracker with:
    1. Template foreground token selection
    2. Identity embeddings
    3. Contrastive learning support
    4. Distractor-aware training
    """

    def __init__(
        self,
        vit_name='vit_base_patch8_224.dino',
        num_queries=17,
        num_decoder_layers=4,
        num_heads=8,
        id_dim=256,
        fg_temp=2.0  # [FIX] Added temperature parameter for template pooling
    ):

        super().__init__()

        # =====================================================
        # BACKBONE
        # =====================================================

        self.backbone = timm.create_model(
            vit_name,
            pretrained=True,
            num_classes=0
        )

        self.backbone.reset_classifier(0)

        self.backbone.patch_embed.strict_img_size = False
        self.backbone.patch_embed.dynamic_img_pad = True

        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]

        # freeze backbone initially
        # 2. Selective Unfreezing: Unfreeze last 4 blocks for adaptation
        for p in self.backbone.parameters():
            p.requires_grad = False
      #  for blk in self.backbone.blocks[-4:]:
       #     for p in blk.parameters():
        #        p.requires_grad = True
        
        self.fg_temp = fg_temp
        self.num_bg_queries = num_queries - 1
        self.num_queries = 1 + self.num_bg_queries

         # Content Embeddings
        self.target_content_embed = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.bg_content_embed = nn.Parameter(torch.randn(1, self.num_bg_queries, self.embed_dim))

        # ---- Create Spatial Reference Grid Buffers
        grid_size = int(math.sqrt(self.num_bg_queries))  # 16
        xs = torch.linspace(0.1, 0.9, grid_size)
        ys = torch.linspace(0.1, 0.9, grid_size)
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        bg_grid = torch.stack([xx, yy], dim=-1).view(-1, 2)

        target_center_coord = torch.tensor([[0.5, 0.5]])
        full_coordinate_grid = torch.cat([target_center_coord, bg_grid], dim=0)
        self.register_buffer("reference_points", full_coordinate_grid)

        # ---- Custom Domain/Crop Tags
        self.template_type_embed = nn.Parameter(torch.randn(1, 1, self.embed_dim))
        self.search_type_embed = nn.Parameter(torch.randn(1, 4, self.embed_dim))

            
              # =====================================================
        # IDENTITY PROJECTION HEAD (SHARED)
        # =====================================================
         # =====================================================
        # TEMPLATE FOREGROUND HEAD
        # =====================================================

        self.template_fg_head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, 1)
        )
        
        # [FIX] Replaced separate template_id_proj and query_id_proj with a SINGLE shared head.
        # This is critical for contrastive learning so positive pairs are mapped to the same space.
        self.id_proj = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, id_dim)
        )

        # =====================================================
        # DECODER
        # =====================================================

         # ---- Stack Sequential Reference-Point Driven Decoder Layers
        self.decoder_layers_custom = nn.ModuleList([
            ConditionalDecoderLayerLast(
                d_model=self.embed_dim,
                nhead=num_heads
            ) for _ in range(num_decoder_layers)
        ])

        # =====================================================
        # BBOX HEAD
        # =====================================================

        self.bbox_offset_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, 2)  # [delta_cx, delta_cy]
            ) for _ in range(num_decoder_layers)
        ])

        self.bbox_size_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, self.embed_dim),
                nn.GELU(),
                nn.Linear(self.embed_dim, 2)  # [w, h]
            ) for _ in range(num_decoder_layers)
        ])


      
        # =====================================================
        # VISIBILITY HEAD
        # =====================================================

        self.score_head = nn.Sequential(
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, self.embed_dim),
            nn.GELU(),
            nn.Linear(self.embed_dim, 1)
        )

    # =========================================================
    # POSITION ENCODING INTERPOLATION
    # =========================================================

    def interpolate_pos_encoding(self, x, H, W):
        pos_embed = self.backbone.pos_embed
        cls_pos_embed = pos_embed[:, :1]
        patch_pos_embed = pos_embed[:, 1:]
        dim = patch_pos_embed.shape[-1]
        orig_size = int(math.sqrt(patch_pos_embed.shape[1]))

        new_h = H // self.patch_size
        new_w = W // self.patch_size

        patch_pos_embed = patch_pos_embed.reshape(1, orig_size, orig_size, dim)
        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)
        
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(new_h, new_w),
            mode='bicubic',
            align_corners=False
        )
        
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1)
        patch_pos_embed = patch_pos_embed.reshape(1, new_h * new_w, dim)
        
        pos_embed = torch.cat([cls_pos_embed, patch_pos_embed], dim=1)
        return pos_embed

    # =========================================================
    # TOKEN EXTRACTION
    # =========================================================

    def extract_tokens(self, x):
        B, C, H, W = x.shape
        x = self.backbone.patch_embed(x)
        
        cls_token = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        
        pos_embed = self.interpolate_pos_encoding(x, H, W)
        x = x + pos_embed
        x = self.backbone.pos_drop(x)
        
        for blk in self.backbone.blocks:
            x = blk(x)
            
        x = self.backbone.norm(x)
        return x, pos_embed

    # =========================================================
    # TEMPLATE POOLING
    # =========================================================

    def add_noise_to_gt_boxes(self, gt_boxes, center_noise_scale=0.015, size_noise_scale=0.015):
           
        # Clone to avoid altering the original tensor in-place
        noisy_boxes = gt_boxes.clone()

        cx, cy, w, h = (
            noisy_boxes[..., 0],
            noisy_boxes[..., 1],
            noisy_boxes[..., 2],
            noisy_boxes[..., 3],
        )

        # 1. Add Center Noise (Scaled by the object's actual width and height)
        # Generates a random value between -1 and 1, then scales it
        noise_cx = (torch.rand_like(cx) * 2 - 1) * (w * center_noise_scale)
        noise_cy = (torch.rand_like(cy) * 2 - 1) * (h * center_noise_scale)

        noisy_cx = cx + noise_cx
        noisy_cy = cy + noise_cy

        # 2. Add Size Noise (Multiplicative scaling so sizes stay proportional)
        # Generates a scaling factor, e.g., if scale=0.05, factor is between 0.95 and 1.05
        scale_w = 1.0 + (torch.rand_like(w) * 2 - 1) * size_noise_scale
        scale_h = 1.0 + (torch.rand_like(h) * 2 - 1) * size_noise_scale

        noisy_w = w * scale_w
        noisy_h = h * scale_h

        # 3. Guardrails & Clamping
        # Ensure sizes don't shrink to zero or negative numbers
        noisy_w = torch.clamp(noisy_w, min=0.01, max=1.0)
        noisy_h = torch.clamp(noisy_h, min=0.01, max=1.0)

        # Ensure centers don't fly off the image boundary
        noisy_cx = torch.clamp(noisy_cx, min=0.0, max=1.0)
        noisy_cy = torch.clamp(noisy_cy, min=0.0, max=1.0)

        # Re-stack into [B, 4] structure
        return torch.stack([noisy_cx, noisy_cy, noisy_w, noisy_h], dim=-1)
    
    def pool_template_tokens(self, template_tokens):
        spatial_tokens = template_tokens[:, 1:]
        fg_logits = self.template_fg_head(spatial_tokens)
        fg_weights = F.softmax(fg_logits, dim=1)
        pooled = (spatial_tokens * fg_weights).sum(dim=1, keepdim=True)
        return pooled

    # =========================================================
    # REGION TOKEN POOLING (For Distractor Embeddings)
    # =========================================================

    def pool_region_tokens(self, tokens, boxes, H, W):
        """
        tokens: (B,N,D)
        boxes: (B,K,4) normalized xyxy
        """
        B, N, D = tokens.shape
        spatial_tokens = tokens[:, 1:]
        
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        spatial_tokens = spatial_tokens.reshape(B, grid_h, grid_w, D)
        
        pooled = []
        for b in range(B):
            sample_embs = []
            for box in boxes[b]:
                x1, y1, x2, y2 = box
                
                px1 = max(int(x1 * grid_w), 0)
                py1 = max(int(y1 * grid_h), 0)
                px2 = min(int(x2 * grid_w), grid_w - 1)
                py2 = min(int(y2 * grid_h), grid_h - 1)
                
                region = spatial_tokens[b, py1:py2+1, px1:px2+1]
                
                if region.numel() == 0:
                    # [FIX] Add small random noise instead of exact zeros.
                    # If we use exact zeros, the linear layer maps them all to the exact same bias vector,
                    # creating duplicate negatives that ruin the contrastive loss gradients.
                    emb = torch.randn(D, device=tokens.device) * 0.01
                else:
                    emb = region.mean(dim=(0, 1))
                    
                sample_embs.append(emb)
                
            sample_embs = torch.stack(sample_embs)
            pooled.append(sample_embs)
            
        pooled = torch.stack(pooled)
        return pooled

    # =========================================================
    # FORWARD
    # =========================================================

    def forward(self, template, search):
        """
        template: (B,1,3,H,W)
        search: (B,4,3,H,W)
        distractor_boxes: (B,K,4) normalized xyxy
        """
             
        B = template.shape[0]
        template = template.squeeze(1)  # [B, 3, H, W]
        # 1. Process Template Token Array
        z, z_pos = self.extract_tokens(template)
        z = z + self.template_type_embed
        #z_pos = self.interpolate_pos_encoding(z, template.shape[-2], template.shape[-1])

        # TEMPLATE FEATURE & EMBEDDING
        # =====================================================
        template_feat = self.pool_template_tokens(z)
            
        # =====================================================
        # DETR QUERIES & DECODER
        # =====================================================
        
        # Assemble the base Content queries
        tgt_target = self.target_content_embed.expand(B, -1, -1) + template_feat
        tgt_bg = self.bg_content_embed.expand(B, -1, -1)

        # =====================================================
        # SEARCH TOKENS
        # =====================================================
        x_tokens = []
        x_pos_all = []
        T = search.shape[1] # currently 1
        
        for t in range(T):
            x_t = search[:, t]
            tokens_t, x_pos = self.extract_tokens(x_t)
            tokens_t = tokens_t + self.search_type_embed[:, t]
            x_tokens.append(tokens_t)
            x_pos_all.append(x_pos)
           
       
        memory_pos = torch.cat([z_pos] + x_pos_all, dim=1)
        
        # =====================================================
        # MEMORY
        # =====================================================
        memory = torch.cat([z] + x_tokens, dim=1)
      
        hs = torch.cat([tgt_target, tgt_bg], dim=1)
      
        # Initialize reference points with ground truth and added noise for robustness during training
       
        batch_ref_points_mem = self.reference_points.unsqueeze(0).expand(B, -1, -1)
        batch_ref_points = batch_ref_points_mem.clone()
     
      
        num_template_tokens = z.shape[1] 
        num_search_tokens = x_tokens[0].shape[1] *4
        total_memory_tokens = num_template_tokens + num_search_tokens

        # Create an attention mask of shape [Num_Queries, Total_Memory_Tokens]
        # False means "allowed to attend", True means "blocked from attending"
        attn_mask = torch.zeros((self.num_queries, total_memory_tokens), device=hs.device).bool()

        # Block Background Queries (index 1 to 36) from looking at Template Tokens
        # Leave Target Query (index 0) completely False so it can see everything
        attn_mask[1:, :num_template_tokens] = True
              
        # Store intermediate predictions for iterative refinement
        intermediate_ref_points = []
        intermediate_boxes = []

        # 4. Sequential Decoder with ITERATIVE reference point updates
        for layer_idx, layer in enumerate(self.decoder_layers_custom):
            # Run decoder layer
            hs = layer(
                tgt=hs,
                memory=memory,
                ref_points=batch_ref_points,
                memory_pos=memory_pos,
                attn_mask=attn_mask
            )

            # Predict box offsets from current hidden states
            raw_offsets = self.bbox_offset_heads[layer_idx](hs)  # [B, Q, 2]
            raw_sizes = self.bbox_size_heads[layer_idx](hs)  # [B, Q, 2]

            # Update reference points for NEXT layer (iterative refinement)
            # Use tanh to allow both positive and negative offsets
            new_ref_points = batch_ref_points + raw_offsets.tanh() * 0.5
            
            # Clamp to valid range [0, 1]
            batch_ref_points = new_ref_points.clamp(0, 1)

            # Store intermediate predictions
            intermediate_ref_points.append(batch_ref_points.clone())
            
            # Construct intermediate box predictions
            pred_boxes_layer = torch.zeros(B, self.num_queries, 4, device=hs.device)
            pred_boxes_layer[..., 0:2] = batch_ref_points
            pred_boxes_layer[..., 2:4] = raw_sizes.sigmoid()
            intermediate_boxes.append(pred_boxes_layer)

        # 5. Final predictions from last decoder layer
        pred_boxes = intermediate_boxes[-1]

        # =====================================================
        # QUERY EMBEDDINGS
        # =====================================================
        
        # [FIX] Use the SHARED id_proj head
        query_embs = self.id_proj(hs)
       # query_emb = F.normalize(query_emb, dim=-1)

        # =====================================================
        # VISIBILITY SCORE
        # =====================================================
        pred_scores = self.score_head(hs)
        pred_scores = pred_scores.sigmoid()

       

        return {
            "pred_boxes": pred_boxes,
            "pred_scores": pred_scores,
            "query_emb": query_embs.detach()
        }

class IdentityAwareTracker(nn.Module):

    """
    Identity-aware DETR tracker with:

    1. Template foreground token selection
    2. Identity embeddings
    3. Contrastive learning support
    4. Distractor-aware training
    """

    def __init__(
        self,
        vit_name='vit_base_patch8_224.dino',
        num_queries=1,
        num_decoder_layers=4,
        num_heads=8,
        id_dim=256
    ):

        super().__init__()

        # =====================================================
        # BACKBONE
        # =====================================================

        self.backbone = timm.create_model(
            vit_name,
            pretrained=True,
            num_classes=0
        )

        self.backbone.reset_classifier(0)

        self.backbone.patch_embed.strict_img_size = False
        self.backbone.patch_embed.dynamic_img_pad = True

        self.embed_dim = self.backbone.embed_dim

        self.patch_size = self.backbone.patch_embed.patch_size[0]

        # freeze backbone initially
        # 2. Selective Unfreezing: Unfreeze last 4 blocks for adaptation
        for p in self.backbone.parameters():
            p.requires_grad = False
        for blk in self.backbone.blocks[-4:]:
            for p in blk.parameters():
                p.requires_grad = True
        

        # =====================================================
        # TYPE EMBEDDINGS
        # =====================================================

        self.template_type_embed = nn.Parameter(
            torch.randn(1, 1, self.embed_dim)
        )

        self.search_type_embed = nn.Parameter(
            torch.randn(1, 4, self.embed_dim)
        )

        # =====================================================
        # QUERIES
        # =====================================================

        self.query_embed = nn.Embedding(
            num_queries,
            self.embed_dim
        )

        # =====================================================
        # TEMPLATE FOREGROUND HEAD
        # =====================================================

        self.template_fg_head = nn.Sequential(

            nn.Linear(self.embed_dim, self.embed_dim),

            nn.GELU(),

            nn.Linear(self.embed_dim, 1)
        )

        # =====================================================
        # TEMPLATE ID HEAD
        # =====================================================

        self.template_id_proj = nn.Sequential(

            nn.Linear(self.embed_dim, self.embed_dim),

            nn.GELU(),

            nn.Linear(self.embed_dim, id_dim)
        )

        # =====================================================
        # QUERY ID HEAD
        # =====================================================

        self.query_id_proj = nn.Sequential(

            nn.Linear(self.embed_dim, self.embed_dim),

            nn.GELU(),

            nn.Linear(self.embed_dim, id_dim)
        )

        # =====================================================
        # DECODER
        # =====================================================

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.embed_dim,
            nhead=num_heads,
            dim_feedforward=2048,
            dropout=0.1,
            batch_first=True
        )

        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_decoder_layers
        )

        # =====================================================
        # BBOX HEAD
        # =====================================================

        self.bbox_head = nn.Sequential(

            nn.Linear(
                self.embed_dim + id_dim,
                self.embed_dim
            ),

            nn.GELU(),

            nn.Linear(
                self.embed_dim,
                self.embed_dim
            ),

            nn.GELU(),

            nn.Linear(
                self.embed_dim,
                4
            )
        )

        # =====================================================
        # VISIBILITY HEAD
        # =====================================================

        self.score_head = nn.Sequential(

            nn.Linear(self.embed_dim, self.embed_dim),

            nn.GELU(),

            nn.Linear(self.embed_dim, self.embed_dim),

            nn.GELU(),

            nn.Linear(self.embed_dim, 1)
        )


    
    # =========================================================
    # POSITION ENCODING INTERPOLATION
    # =========================================================

    def interpolate_pos_encoding(self, x, H, W):

        pos_embed = self.backbone.pos_embed

        cls_pos_embed = pos_embed[:, :1]

        patch_pos_embed = pos_embed[:, 1:]

        dim = patch_pos_embed.shape[-1]

        orig_size = int(
            math.sqrt(patch_pos_embed.shape[1])
        )

        new_h = H // self.patch_size
        new_w = W // self.patch_size

        patch_pos_embed = patch_pos_embed.reshape(
            1,
            orig_size,
            orig_size,
            dim
        )

        patch_pos_embed = patch_pos_embed.permute(
            0, 3, 1, 2
        )

        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(new_h, new_w),
            mode='bicubic',
            align_corners=False
        )

        patch_pos_embed = patch_pos_embed.permute(
            0, 2, 3, 1
        )

        patch_pos_embed = patch_pos_embed.reshape(
            1,
            new_h * new_w,
            dim
        )

        pos_embed = torch.cat(
            [cls_pos_embed, patch_pos_embed],
            dim=1
        )

        return pos_embed

    # =========================================================
    # TOKEN EXTRACTION
    # =========================================================

    def extract_tokens(self, x):

        B, C, H, W = x.shape

        x = self.backbone.patch_embed(x)

        cls_token = self.backbone.cls_token.expand(
            B,
            -1,
            -1
        )

        x = torch.cat(
            [cls_token, x],
            dim=1
        )

        pos_embed = self.interpolate_pos_encoding(
            x,
            H,
            W
        )

        x = x + pos_embed

        x = self.backbone.pos_drop(x)

        for blk in self.backbone.blocks:

            x = blk(x)

        x = self.backbone.norm(x)

        return x

    # =========================================================
    # TEMPLATE POOLING
    # =========================================================

    def pool_template_tokens(self, template_tokens):

        """
        Learns target-specific template regions.
        """

        spatial_tokens = template_tokens[:, 1:]

        fg_logits = self.template_fg_head(
            spatial_tokens
        )

        fg_weights = F.softmax(
            fg_logits,
            dim=1
        )

        pooled = (
            spatial_tokens * fg_weights
        ).sum(dim=1)

        return pooled, fg_logits

    # =========================================================
    # REGION TOKEN POOLING
    # used for distractor embeddings
    # =========================================================

    def pool_region_tokens(
        self,
        tokens,
        boxes,
        H,
        W
    ):

        """
        tokens:
            (B,N,D)

        boxes:
            (B,K,4)
            normalized xyxy
        """

        B, N, D = tokens.shape

        spatial_tokens = tokens[:, 1:]

        grid_h = H // self.patch_size
        grid_w = W // self.patch_size

        spatial_tokens = spatial_tokens.reshape(
            B,
            grid_h,
            grid_w,
            D
        )

        pooled = []

        for b in range(B):

            sample_embs = []

            for box in boxes[b]:

                x1, y1, x2, y2 = box

                px1 = int(x1 * grid_w)
                py1 = int(y1 * grid_h)

                px2 = int(x2 * grid_w)
                py2 = int(y2 * grid_h)

                px1 = max(px1, 0)
                py1 = max(py1, 0)

                px2 = min(px2, grid_w - 1)
                py2 = min(py2, grid_h - 1)

                region = spatial_tokens[
                    b,
                    py1:py2+1,
                    px1:px2+1
                ]

                if region.numel() == 0:

                    emb = torch.zeros(
                        D,
                        device=tokens.device
                    )

                else:

                    emb = region.mean(dim=(0,1))

                sample_embs.append(emb)

            sample_embs = torch.stack(sample_embs)

            pooled.append(sample_embs)

        pooled = torch.stack(pooled)

        return pooled

    # =========================================================
    # FORWARD
    # =========================================================

    def forward(
        self,
        template,
        search
    ):

        """
        template:
            (B,3,H,W)

        search:
            (B,T,3,H,W)

        distractor_boxes:
            (B,K,4)
            normalized xyxy
        """
        template = template.squeeze(1)

        search = search.squeeze(1)


        B = template.shape[0]

        # =====================================================
        # TEMPLATE TOKENS
        # =====================================================

        z = self.extract_tokens(template)

        z = z + self.template_type_embed

        # =====================================================
        # SEARCH TOKENS
        # =====================================================

        all_search_tokens = []

        T = search.shape[1]

        for t in range(T):

            x_t = search[:, t]

            tokens_t = self.extract_tokens(x_t)

            tokens_t = tokens_t + self.search_type_embed[:, t]


            all_search_tokens.append(tokens_t)

        x = torch.cat(
            all_search_tokens,
            dim=1
        )

        # =====================================================
        # MEMORY
        # =====================================================

        memory = torch.cat(
            [z, x],
            dim=1
        )

        # =====================================================
        # TEMPLATE FEATURE
        # =====================================================

        template_feat, fg_logits = self.pool_template_tokens(z)

        # =====================================================
        # TEMPLATE EMBEDDING
        # =====================================================

        template_emb = self.template_id_proj(
            template_feat
        )

        template_emb = F.normalize(
            template_emb,
            dim=-1
        )

        # =====================================================
        # DETR QUERIES
        # =====================================================

        queries = self.query_embed.weight.unsqueeze(0)

        queries = queries.repeat(B, 1, 1)

        queries = queries + template_feat.unsqueeze(1)

        # =====================================================
        # DECODER
        # =====================================================

        hs = self.decoder(
            tgt=queries,
            memory=memory
        )

        # =====================================================
        # QUERY EMBEDDINGS
        # =====================================================

        query_emb = self.query_id_proj(hs)

        query_emb = F.normalize(
            query_emb,
            dim=-1
        )

        # =====================================================
        # BBOX PREDICTION
        # =====================================================

        bbox_input = torch.cat(
            [hs, query_emb],
            dim=-1
        )

        pred_boxes = self.bbox_head(
            bbox_input
        )

        pred_boxes = pred_boxes.sigmoid()

        # =====================================================
        # VISIBILITY SCORE
        # =====================================================

        pred_scores = self.score_head(hs)

        pred_scores = pred_scores.sigmoid()

        # =====================================================
        # NEGATIVE EMBEDDINGS
        # =====================================================

        neg_embs = None

        if distractor_boxes is not None:
           
            neg_feats = self.pool_region_tokens(
                tokens=all_search_tokens[-1],
                boxes=distractor_boxes,
                H=search.shape[-2],
                W=search.shape[-1]
            )

            neg_embs = self.template_id_proj(
                neg_feats
            )

            neg_embs = F.normalize(
                neg_embs,
                dim=-1
            )

        return {

            "pred_boxes": pred_boxes,

            "pred_scores": pred_scores,

            "query_emb": query_emb,

            "template_emb": template_emb,

            "neg_embs": neg_embs,

            "template_fg_logits": fg_logits
        }




# =========================================================
# CONTRASTIVE IDENTITY LOSS
# =========================================================

# =========================================================
# BOX CONVERSION
# =========================================================

def box_cxcywh_to_xyxy(x):

    """
    x: (...,4)
    """

    cx, cy, w, h = x.unbind(-1)

    x1 = cx - 0.5 * w
    y1 = cy - 0.5 * h
    x2 = cx + 0.5 * w
    y2 = cy + 0.5 * h

    return torch.stack(
        [x1, y1, x2, y2],
        dim=-1
    )


# =========================================================
# BOX AREA
# =========================================================

def box_area(boxes):

    return (
        (boxes[..., 2] - boxes[..., 0]).clamp(min=0)
        *
        (boxes[..., 3] - boxes[..., 1]).clamp(min=0)
    )


# =========================================================
# GENERALIZED IOU
# =========================================================

def generalized_box_iou(boxes1, boxes2):

    """
    boxes1: (B,4)
    boxes2: (B,4)
    """

    # ---------------------------------------------
    # INTERSECTION
    # ---------------------------------------------

    x1 = torch.max(boxes1[:, 0], boxes2[:, 0])
    y1 = torch.max(boxes1[:, 1], boxes2[:, 1])

    x2 = torch.min(boxes1[:, 2], boxes2[:, 2])
    y2 = torch.min(boxes1[:, 3], boxes2[:, 3])

    inter = (
        (x2 - x1).clamp(min=0)
        *
        (y2 - y1).clamp(min=0)
    )

    # ---------------------------------------------
    # UNION
    # ---------------------------------------------

    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    union = area1 + area2 - inter

    iou = inter / (union + 1e-6)

    # ---------------------------------------------
    # ENCLOSING BOX
    # ---------------------------------------------

    xc1 = torch.min(boxes1[:, 0], boxes2[:, 0])
    yc1 = torch.min(boxes1[:, 1], boxes2[:, 1])

    xc2 = torch.max(boxes1[:, 2], boxes2[:, 2])
    yc2 = torch.max(boxes1[:, 3], boxes2[:, 3])

    area_c = (
        (xc2 - xc1).clamp(min=0)
        *
        (yc2 - yc1).clamp(min=0)
    )

    giou = iou - (area_c - union) / (area_c + 1e-6)

    return giou


# =========================================================
# DETR TRACKING LOSS
# =========================================================

class DETRTrackingLoss(nn.Module):

    def __init__(
        self,
        l1_weight=5.0,
        giou_weight=2.0
    ):
        super().__init__()

        self.l1_weight = l1_weight
        self.giou_weight = giou_weight
        self.id_loss = ContrastiveIDLoss()

    def forward(self, pred_boxes, target_boxes, query_emb, template_emb, neg_embs):

        """
        pred_boxes:
            (B,1,4)
            normalized cxcywh

        target_boxes:
            (B,4)
            normalized cxcywh
        """

        # ---------------------------------------------
        # REMOVE QUERY DIM
        # ---------------------------------------------

        pred_boxes = pred_boxes[:, 0]

        # ---------------------------------------------
        # L1 LOSS
        # ---------------------------------------------

        l1_loss = F.l1_loss(
            pred_boxes,
            target_boxes,
            reduction='mean'
        )

        # ---------------------------------------------
        # GIOU LOSS
        # ---------------------------------------------

        pred_xyxy = box_cxcywh_to_xyxy(pred_boxes)

        target_xyxy = box_cxcywh_to_xyxy(target_boxes)

        giou = generalized_box_iou(
            pred_xyxy,
            target_xyxy
        )

        giou_loss = (1 - giou).mean()
        id_loss = self.id_loss(query_emb, template_emb, neg_embs)

        # ---------------------------------------------
        # TOTAL
        # ---------------------------------------------

        total_loss = (
            self.l1_weight * l1_loss
            +
            self.giou_weight * giou_loss
          #  +
           # id_loss
        )



        return { total_loss,l1_loss, giou_loss }

class ContrastiveIDLoss(nn.Module):

    def __init__(
        self,
        temperature=0.07
    ):

        super().__init__()

        self.temperature = temperature

    def forward(
        self,
        query_emb,
        template_emb,
        neg_embs
    ):

        """
        query_emb:
            (B,D)

        template_emb:
            (B,D)

        neg_embs:
            (B,K,D)
        """

        # =====================================================
        # POSITIVE SIMILARITY
        # =====================================================

        pos = (
            query_emb *
            template_emb
        ).sum(-1, keepdim=True)

        # =====================================================
        # NEGATIVE SIMILARITY
        # =====================================================

        neg = torch.einsum(
            'bd,bkd->bk',
            query_emb,
            neg_embs
        )

        # =====================================================
        # LOGITS
        # =====================================================

        logits = torch.cat(
            [pos, neg],
            dim=1
        )

        logits = logits / self.temperature

        # =====================================================
        # LABELS
        # positive is index 0
        # =====================================================

        labels = torch.zeros(
            logits.shape[0],
            dtype=torch.long,
            device=logits.device
        )

        # =====================================================
        # NCE LOSS
        # =====================================================

        loss = F.cross_entropy(
            logits,
            labels
        )

        return loss