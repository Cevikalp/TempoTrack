import os
import sys
import torch
import numpy as np
from PIL import Image
import cv2

from smart_tracker import SmartTracker, MainModel, BEST_CFG, PLAIN_CFG, ORACLE_ONLY_CFG
from global_redetector import GlobalRedetector, make_template, detect_local


# =========================================================
# DRAW BBOX
# =========================================================
def draw_bbox(img, bbox, color=(0,255,0)):
    x, y, w, h = map(int, bbox)
    pt1 = (x, y)
    pt2 = (x + w, y + h)
    return cv2.rectangle(img.copy(), pt1, pt2, color, 2)


# =========================================================
# LOAD FRAMES FROM FOLDER
# =========================================================
def load_frames(folder):
    frames = sorted(
        [f for f in os.listdir(folder) if f.endswith(('.jpg','.png'))],
        key=lambda f: int(''.join(filter(str.isdigit, f)))
    )
    return [os.path.join(folder, f) for f in frames]


# =========================================================
# LOAD MODELS
# =========================================================
def load_main(kind, device):
    """
    kind: 'id'      -> IdentityAwareTrackerOriginal (main_train_transtrack_sota_2_sota2.py)
          'full'    -> FullTracker (Transformer_Tracker/sota_models_v4.py)
          'full_v5' -> fine-tuned FullTracker with candidate elimination
          'full_v6' -> TrackerV6 (two templates + previous frame, centre head)
    """
    if kind == 'id':
        from detr_id_model import IdentityAwareTrackerOriginal
        model = IdentityAwareTrackerOriginal()
        checkpoint = torch.load("models/checkpoint.pth", map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
    elif kind == 'full_v6':
        # TrackerV6 (main_train_transtrack_v6.py); its settings are stored next
        # to the weights. V6_WEIGHTS can point at another file (without .pth).
        import json
        sys.path.insert(0, ".")
        from sota_models_v6 import TrackerV6
        base = os.environ.get("V6_WEIGHTS", "models/tempotrack_dino3L_got")
        with open(base + ".json") as f:
            info = json.load(f)
        model = TrackerV6(backbone=info.get('backbone', 'mae'), num_prev=info['num_prev'],
                          keep_ratio=info['keep_ratio'], drop_path=0.0, pretrained=False,
                          search_size=info.get('search_size'), template_size=info.get('template_size'),
                          lora_rank=info.get('lora_rank', 0), lora_alpha=info.get('lora_alpha'))
        model.load_state_dict(torch.load(base + ".pth", map_location='cpu'))
        model.merge_lora()
    elif kind == 'full_v5':
        # fine-tuned FullTracker with early candidate elimination
        # (main_train_transtrack_v5.py); the keep ratio it was trained with is
        # stored next to the weights
        import json
        sys.path.insert(0, ".")
        from sota_models_v5 import FullTrackerCE, Track3DTokenEmbedder
        base = "models/model_epoch_v5"
        with open(base + ".json") as f:
            keep_ratio = json.load(f)['keep_ratio']
        model = FullTrackerCE(Track3DTokenEmbedder(embed_dim=768), keep_ratio=keep_ratio)
        model.load_state_dict(torch.load(base + ".pth", map_location='cpu'))
    else:
        sys.path.insert(0, ".")
        from sota_models_v4 import FullTracker, Track3DTokenEmbedder
        model = FullTracker(Track3DTokenEmbedder(embed_dim=768))
        model.load_state_dict(torch.load("models/model_epoch.pth", map_location='cpu'))

    return MainModel(model, kind, device)


def load_redetector(device):
    # REDET_WEIGHTS can point at another checkpoint (e.g. models/redetector_v2_best.pth)
    path = os.environ.get("REDET_WEIGHTS", "models/redetector_d.pth")
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    from global_redetector_m import build_redetector     # v1 (ViT-S) or medium (ViT-M) checkpoint
    redetector = build_redetector(ckpt)
    redetector.load_state_dict(ckpt['model_state_dict'])
    if hasattr(redetector, 'merge_lora'):
        redetector.merge_lora()                          # DINOv2 re-detector trained with LoRA
    return redetector.to(device).eval()


# =========================================================
# MAIN FUNCTION
# =========================================================
def main():

    # -------------------------
    # SETTINGS
    # -------------------------
    device = "cuda:3" if torch.cuda.is_available() else "cpu"
    main_kind = "full_v6"   # 'full_v6', 'full_v5', 'full', 'id', or None = oracle only
    use_oracle = False      # True: main tracker + oracle, False: main tracker alone
    video_path = "data/got10k/test/GOT-10k_Test_000065"   # folder of frames

    # FIRST FRAME BBOX (x, y, w, h)
    ann_path = os.path.join(video_path, 'groundtruth.txt')

    try:
        ann = np.loadtxt(ann_path, delimiter=',')
    except:
        ann = np.loadtxt(ann_path)

    if ann.ndim == 1:
        ann = ann.reshape(-1, 4)
    init_bbox = ann[0].tolist()  # use GT of first frame as init bbox

    # -------------------------
    # LOAD MODELS
    # -------------------------
    main_model = load_main(main_kind, device) if main_kind is not None else None
    redetector = load_redetector(device)

    frame_paths = load_frames(video_path)
    first_frame = np.array(Image.open(frame_paths[0]).convert("RGB"))

    # -------------------------
    # INIT TRACKER
    # -------------------------
    # the oracle always uses the first-frame template
    redet_template = make_template(first_frame, init_bbox, redetector.template_size)

    tracker = SmartTracker(
        main_model,
        oracle=lambda frame, t: redetector.detect_candidates(frame, redet_template),
        oracle_local=lambda frame, bbox, factor: detect_local(redetector, frame, redet_template, bbox, factor),
        cfg=ORACLE_ONLY_CFG if main_kind is None else (BEST_CFG if use_oracle else PLAIN_CFG)[main_kind]
    )
    tracker.init(first_frame, init_bbox)

    # -------------------------
    # TRACK LOOP
    # -------------------------
    results = []
    W, H = first_frame.shape[1], first_frame.shape[0]

    for i, frame_path in enumerate(frame_paths):

        frame = np.array(Image.open(frame_path).convert("RGB"))

        if i == 0:
            bbox = init_bbox
        else:
            bbox = tracker.track(frame)
            info = tracker.info
            print(f"frame {i}  main score {info['s_main']:.2f}  oracle score {info['o_top']:.2f}"
                  + ("  RESTART from oracle" if info['restart'] else ""))

        results.append(bbox)

        # -------------------------
        # VISUALIZATION
        # -------------------------
        frame_vis = cv2.resize(frame, (W//2, H//2))
        bbox_vis = [bbox[0]/2, bbox[1]/2, bbox[2]/2, bbox[3]/2]

        # red on the frames where the oracle restarted the tracker
        restarted = i > 0 and tracker.info['restart']
        vis = draw_bbox(frame_vis, bbox_vis, color=(255,0,0) if restarted else (0,255,0))

        vis = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        cv2.imshow("Tracking", vis)

        key = cv2.waitKey(30)
        if key == 27:  # ESC
            break

    cv2.destroyAllWindows()

    # -------------------------
    # SAVE RESULTS
    # -------------------------
    np.savetxt("tracking_results.txt", results, delimiter=",")
    print("restarts:", tracker.num_restarts)


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    main()
