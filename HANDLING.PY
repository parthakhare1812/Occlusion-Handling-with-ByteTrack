import torch
from yolov5.utils.plots import Annotator
from tracker.byte_tracker import BYTETracker # Advanced Multi-Object Tracker

# 1. Load Model
model = torch.hub.load('ultralytics/yolov5', 'custom', path='models/surgical_tools.pt')
tracker = BYTETracker(args) # Handles ID persistence during occlusion

def surgical_audit(frame, tool_registry):
    # Detect tools
    results = model(frame)
    detections = results.xyxy[0].cpu().numpy()
    
    # 2. Association & Tracking (The Occlusion Fix)
    # ByteTrack keeps 'Track IDs' alive even if detection confidence drops to 0.1
    tracks = tracker.update(detections, frame)
    
    for track in tracks:
        tool_id = track.track_id
        if track.is_activated:
            # If the tool 'reappears' in the same spot, it maintains its ID
            # This prevents double-counting after a hand moves away
            update_digital_count(tool_id, track.class_id)