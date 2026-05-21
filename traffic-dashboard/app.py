"""
Traffic Analysis Dashboard - Enhanced Version
Records ALL vehicle movements including entry/exit points and travel directions
"""

import os
import cv2
import json
import uuid
import pandas as pd
import numpy as np
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file, url_for
from werkzeug.utils import secure_filename
from pathlib import Path
import easyocr
from shapely.geometry import Point, Polygon
from ultralytics import YOLO
from collections import defaultdict
import tempfile
import subprocess
import shutil
import math


app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'outputs'
app.config['TEMP_FOLDER'] = 'temp'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB
app.config['ALLOWED_EXTENSIONS'] = {'mp4', 'avi', 'mov', 'mkv'}

# Ensure directories exist
for folder in [app.config['UPLOAD_FOLDER'], app.config['OUTPUT_FOLDER'], app.config['TEMP_FOLDER']]:
    os.makedirs(folder, exist_ok=True)

ocr_reader = None
sessions = {}


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def get_ocr_reader():
    """Lazy load OCR reader"""
    global ocr_reader
    if ocr_reader is None:
        try:
            ocr_reader = easyocr.Reader(['en'], gpu=True)
        except:
            ocr_reader = easyocr.Reader(['en'], gpu=False)
    return ocr_reader


def extract_timestamp_from_frame(frame, roi=(0, 0, 400, 100)):
    """Extract timestamp from video frame using OCR"""
    try:
        x, y, w, h = roi
        timestamp_region = frame[y:y+h, x:x+w]
        reader = get_ocr_reader()
        results = reader.readtext(timestamp_region)
        if results:
            text = max(results, key=lambda x: x[2])[1]
            return text.strip()
    except Exception as e:
        print(f"OCR Error: {e}")
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def get_centroid(bbox):
    """Get centroid of bounding box"""
    x1, y1, x2, y2 = bbox
    return Point((x1 + x2) / 2, (y1 + y2) / 2)


def calculate_direction_vector(point1, point2):
    """Calculate direction vector between two points"""
    dx = point2.x - point1.x
    dy = point2.y - point1.y
    return dx, dy


def get_cardinal_direction(dx, dy):
    """Convert direction vector to cardinal direction (N, S, E, W, NE, etc.)"""
    if dx == 0 and dy == 0:
        return "Stationary"
    
    angle = math.atan2(dy, dx) * 180 / math.pi
    angle = (angle + 360) % 360  # Normalize to 0-360
    
    # Define direction ranges
    directions = [
        (22.5, 67.5, "SE"),    # Southeast
        (67.5, 112.5, "S"),    # South
        (112.5, 157.5, "SW"),  # Southwest
        (157.5, 202.5, "W"),   # West
        (202.5, 247.5, "NW"),  # Northwest
        (247.5, 292.5, "N"),   # North
        (292.5, 337.5, "NE"),  # Northeast
        (337.5, 360, "E"),     # East (wrap around)
        (0, 22.5, "E"),        # East
    ]
    
    for start, end, direction in directions:
        if start <= angle < end:
            return direction
    
    return "E"  # Default to East


class EnhancedVehicleTracker:
    """Enhanced tracker that records ALL vehicle movements"""
    
    def __init__(self, zones, zone_names):
        self.zones = zones
        self.zone_names = zone_names
        self.vehicle_history = defaultdict(lambda: {
            'class': None,
            'first_seen': None,
            'last_seen': None,
            'first_zone': None,
            'last_zone': None,
            'zones_visited': [],
            'zone_transitions': [],
            'positions': [],  # Track centroids over time
            'entry_point': None,
            'exit_point': None,
            'travel_direction': None,
        })
        
        # Separate data structures for different reports
        self.all_detections = []  # Every frame detection
        self.zone_entries = []    # When vehicles enter zones
        self.zone_exits = []      # When vehicles exit zones
        self.zone_transitions = [] # Zone-to-zone movements
        self.vehicle_summaries = [] # Per-vehicle summary
    
    def update(self, track_id, bbox, class_name, timestamp, frame_num):
        """Update vehicle tracking with comprehensive data"""
        centroid = get_centroid(bbox)
        current_zone = None
        
        # Find which zone the vehicle is in
        for zone_id, polygon in enumerate(self.zones):
            if polygon.contains(centroid):
                current_zone = zone_id
                break
        
        vehicle = self.vehicle_history[track_id]
        
        # Initialize vehicle data
        if vehicle['class'] is None:
            vehicle['class'] = class_name
            vehicle['first_seen'] = frame_num
            vehicle['entry_point'] = centroid
        
        # Update last seen
        vehicle['last_seen'] = frame_num
        vehicle['exit_point'] = centroid
        
        # Track position for direction calculation
        vehicle['positions'].append({
            'frame': frame_num,
            'centroid': centroid,
            'zone': current_zone
        })
        
        # Record detection (every frame)
        zone_name = self.zone_names.get(current_zone, "No Zone") if current_zone is not None else "No Zone"
        self.all_detections.append({
            'Timestamp': timestamp,
            'Frame': frame_num,
            'Vehicle_ID': track_id,
            'Class': class_name,
            'Current_Zone': zone_name,
            'Position_X': int(centroid.x),
            'Position_Y': int(centroid.y),
            'BBox': f"{int(bbox[0])},{int(bbox[1])},{int(bbox[2])},{int(bbox[3])}"
        })
        
        # Handle zone entry/exit
        if current_zone is not None:
            # Check if this is a new zone entry
            if current_zone not in vehicle['zones_visited']:
                vehicle['zones_visited'].append(current_zone)
                
                # Record zone entry
                if vehicle['first_zone'] is None:
                    vehicle['first_zone'] = current_zone
                
                self.zone_entries.append({
                    'Timestamp': timestamp,
                    'Frame': frame_num,
                    'Vehicle_ID': track_id,
                    'Class': class_name,
                    'Zone_Entered': self.zone_names.get(current_zone),
                    'Entry_Position': f"({int(centroid.x)}, {int(centroid.y)})"
                })
                
                print(f"Vehicle {track_id} ({class_name}) entered {self.zone_names.get(current_zone)}")
            
            # Check for zone transition
            if len(vehicle['zone_transitions']) > 0:
                last_transition_zone = vehicle['zone_transitions'][-1]
                if last_transition_zone != current_zone:
                    # Zone transition detected
                    origin = self.zone_names.get(last_transition_zone)
                    destination = self.zone_names.get(current_zone)
                    direction = f"{origin}-to-{destination}"
                    
                    vehicle['zone_transitions'].append(current_zone)
                    
                    self.zone_transitions.append({
                        'Timestamp': timestamp,
                        'Frame': frame_num,
                        'Vehicle_ID': track_id,
                        'Class': class_name,
                        'Origin_Zone': origin,
                        'Destination_Zone': destination,
                        'Direction': direction
                    })
                    
                    print(f"Movement: {direction} - Vehicle {track_id} ({class_name})")
            else:
                vehicle['zone_transitions'].append(current_zone)
            
            vehicle['last_zone'] = current_zone
    
    def finalize_tracking(self):
        """Process final vehicle summaries"""
        print("\nFinalizing vehicle tracking data...")
        
        for track_id, vehicle in self.vehicle_history.items():
            # Calculate travel direction
            if len(vehicle['positions']) >= 2:
                first_pos = vehicle['positions'][0]['centroid']
                last_pos = vehicle['positions'][-1]['centroid']
                dx, dy = calculate_direction_vector(first_pos, last_pos)
                vehicle['travel_direction'] = get_cardinal_direction(dx, dy)
                
                # Calculate total distance traveled
                total_distance = math.sqrt(dx**2 + dy**2)
            else:
                vehicle['travel_direction'] = "Unknown"
                total_distance = 0
            
            # Calculate duration
            duration_frames = vehicle['last_seen'] - vehicle['first_seen'] if vehicle['last_seen'] else 0
            
            # Get entry and exit zones
            entry_zone = self.zone_names.get(vehicle['first_zone'], "No Zone") if vehicle['first_zone'] is not None else "No Zone"
            exit_zone = self.zone_names.get(vehicle['last_zone'], "No Zone") if vehicle['last_zone'] is not None else "No Zone"
            
            # Zones visited
            zones_visited = [self.zone_names.get(z, f"Zone_{z}") for z in vehicle['zones_visited']]
            
            # Number of zone transitions
            num_transitions = len(vehicle['zone_transitions']) - 1 if len(vehicle['zone_transitions']) > 1 else 0
            
            self.vehicle_summaries.append({
                'Vehicle_ID': track_id,
                'Class': vehicle['class'],
                'First_Seen_Frame': vehicle['first_seen'],
                'Last_Seen_Frame': vehicle['last_seen'],
                'Duration_Frames': duration_frames,
                'Entry_Zone': entry_zone,
                'Exit_Zone': exit_zone,
                'Zones_Visited': ', '.join(zones_visited),
                'Num_Zone_Transitions': num_transitions,
                'Travel_Direction': vehicle['travel_direction'],
                'Distance_Pixels': int(total_distance),
                'Entry_Position': f"({int(vehicle['entry_point'].x)}, {int(vehicle['entry_point'].y)})" if vehicle['entry_point'] else "N/A",
                'Exit_Position': f"({int(vehicle['exit_point'].x)}, {int(vehicle['exit_point'].y)})" if vehicle['exit_point'] else "N/A"
            })
        
        print(f"Processed {len(self.vehicle_summaries)} vehicle summaries")
    
    def get_statistics(self):
        """Get comprehensive statistics"""
        total_vehicles = len(self.vehicle_history)
        total_zone_entries = len(self.zone_entries)
        total_transitions = len(self.zone_transitions)
        
        class_counts = defaultdict(int)
        direction_counts = defaultdict(int)
        zone_entry_counts = defaultdict(int)
        
        for vehicle in self.vehicle_summaries:
            class_counts[vehicle['Class']] += 1
            if vehicle['Travel_Direction']:
                direction_counts[vehicle['Travel_Direction']] += 1
            if vehicle['Entry_Zone'] != "No Zone":
                zone_entry_counts[vehicle['Entry_Zone']] += 1
        
        return {
            'total_vehicles': total_vehicles,
            'total_zone_entries': total_zone_entries,
            'total_transitions': total_transitions,
            'class_distribution': dict(class_counts),
            'direction_distribution': dict(direction_counts),
            'zone_entry_counts': dict(zone_entry_counts)
        }
    
    def save_all_reports(self, session_id, output_folder):
        """Save comprehensive reports"""
        print("\nGenerating comprehensive reports...")
        
        # 1. All Detections (Frame-by-frame) - CSV only (can be large)
        detections_csv = os.path.join(output_folder, f"{session_id}_all_detections.csv")
        df_detections = pd.DataFrame(self.all_detections)
        df_detections.to_csv(detections_csv, index=False)
        print(f"✓ Saved all detections: {len(self.all_detections)} records")
        
        # 2. Zone Entries - CSV
        entries_csv = os.path.join(output_folder, f"{session_id}_zone_entries.csv")
        df_entries = pd.DataFrame(self.zone_entries) if self.zone_entries else pd.DataFrame()
        df_entries.to_csv(entries_csv, index=False)
        print(f"✓ Saved zone entries: {len(self.zone_entries)} records")
        
        # 3. Zone Transitions - CSV
        transitions_csv = os.path.join(output_folder, f"{session_id}_zone_transitions.csv")
        df_transitions = pd.DataFrame(self.zone_transitions) if self.zone_transitions else pd.DataFrame()
        df_transitions.to_csv(transitions_csv, index=False)
        print(f"✓ Saved zone transitions: {len(self.zone_transitions)} records")
        
        # 4. Vehicle Summaries - CSV
        summaries_csv = os.path.join(output_folder, f"{session_id}_vehicle_summaries.csv")
        df_summaries = pd.DataFrame(self.vehicle_summaries) if self.vehicle_summaries else pd.DataFrame()
        df_summaries.to_csv(summaries_csv, index=False)
        print(f"✓ Saved vehicle summaries: {len(self.vehicle_summaries)} records")
        
        # 5. Comprehensive Excel Report
        excel_path = os.path.join(output_folder, f"{session_id}_complete_report.xlsx")
        
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            # Sheet 1: Summary Statistics
            stats = self.get_statistics()
            stats_data = [
                ['Metric', 'Value'],
                ['Total Vehicles Detected', stats['total_vehicles']],
                ['Total Zone Entries', stats['total_zone_entries']],
                ['Total Zone Transitions', stats['total_transitions']],
                ['', ''],
                ['Vehicle Class Distribution', ''],
            ]
            for class_name, count in stats['class_distribution'].items():
                stats_data.append([class_name, count])
            
            stats_data.extend([['', ''], ['Travel Direction Distribution', '']])
            for direction, count in stats['direction_distribution'].items():
                stats_data.append([direction, count])
            
            stats_data.extend([['', ''], ['Zone Entry Distribution', '']])
            for zone, count in stats['zone_entry_counts'].items():
                stats_data.append([zone, count])
            
            pd.DataFrame(stats_data).to_excel(writer, sheet_name='Statistics', index=False, header=False)
            
            # Sheet 2: Vehicle Summaries
            if not df_summaries.empty:
                df_summaries.to_excel(writer, sheet_name='Vehicle_Summaries', index=False)
            
            # Sheet 3: Zone Transitions
            if not df_transitions.empty:
                df_transitions.to_excel(writer, sheet_name='Zone_Transitions', index=False)
            
            # Sheet 4: Zone Entries
            if not df_entries.empty:
                df_entries.to_excel(writer, sheet_name='Zone_Entries', index=False)
            
            # Sheet 5: Transition Summary (aggregated)
            if not df_transitions.empty:
                transition_summary = df_transitions.groupby(['Origin_Zone', 'Destination_Zone', 'Class']).size().reset_index(name='Count')
                transition_summary.to_excel(writer, sheet_name='Transition_Summary', index=False)
            
            # Sheet 6: Direction Summary (aggregated)
            if not df_summaries.empty:
                direction_summary = df_summaries.groupby(['Travel_Direction', 'Class']).size().reset_index(name='Count')
                direction_summary.to_excel(writer, sheet_name='Direction_Summary', index=False)
        
        print(f"✓ Generated comprehensive Excel report")
        
        return {
            'all_detections': detections_csv,
            'zone_entries': entries_csv,
            'zone_transitions': transitions_csv,
            'vehicle_summaries': summaries_csv,
            'excel_report': excel_path
        }


def find_ffmpeg():
    """Find FFmpeg executable"""
    ffmpeg_cmd = shutil.which('ffmpeg')
    if ffmpeg_cmd:
        return ffmpeg_cmd
    
    local_paths = [
        os.path.join(os.getcwd(), 'ffmpeg', 'bin', 'ffmpeg.exe'),
        os.path.join(os.getcwd(), 'outputs', 'ffmpeg-7.1.1-full_build', 'bin', 'ffmpeg.exe'),
        r"D:\BEU\7th_Sem\Project I\claude\one\outputs\ffmpeg-7.1.1-full_build\bin\ffmpeg.exe"
    ]
    
    for path in local_paths:
        if os.path.exists(path):
            return path
    
    common_paths = ['/usr/bin/ffmpeg', '/usr/local/bin/ffmpeg']
    for path in common_paths:
        if os.path.exists(path):
            return path
    
    return None


def convert_to_h264(input_path, output_path):
    """Convert video to H.264 format"""
    if not os.path.exists(input_path):
        return False
    
    ffmpeg_exe = find_ffmpeg()
    if not ffmpeg_exe:
        print("FFmpeg not available - skipping conversion")
        return False
    
    cmd = [
        ffmpeg_exe, "-y", "-i", input_path,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-profile:v", "baseline", "-level", "3.0",
        "-movflags", "+faststart", "-preset", "medium",
        "-crf", "23", output_path
    ]
    
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        if os.path.exists(output_path):
            print(f"✓ Video converted to H.264: {output_path}")
            return True
        return False
    except Exception as e:
        print(f"FFmpeg conversion failed: {e}")
        return False

def generate_insights(stats, transitions, summaries):
    insights = {}

    zone_counts = stats.get('zone_entry_counts', {})
    total = sum(zone_counts.values()) if zone_counts else 0

    # 🥇 Busiest Zone
    if zone_counts:
        busiest = max(zone_counts, key=zone_counts.get)
        percent = (zone_counts[busiest] / total) * 100 if total > 0 else 0
        insights['busiest_zone'] = f"🚦 {busiest} is busiest ({percent:.1f}% traffic)"

    # 🥈 Direction Insight
    directions = stats.get('direction_distribution', {})
    if directions:
        top_dir = max(directions, key=directions.get)
        insights['direction'] = f"🧭 Majority vehicles moving {top_dir}"

    # 🥉 Dominant Flow
    from collections import Counter
    flows = [(t['Origin_Zone'], t['Destination_Zone']) for t in transitions]
    if flows:
        flow_counts = Counter(flows)
        (o, d), count = flow_counts.most_common(1)[0]
        insights['flow'] = f"🔁 Dominant flow: {o} → {d} ({count} vehicles)"

    # 🚨 Congestion
    if zone_counts and len(zone_counts) > 1:
        max_zone = max(zone_counts.values())
        min_zone = min(zone_counts.values())

        if max_zone > 2 * min_zone:
            insights['congestion'] = "⚠ High congestion imbalance detected"

    # 💡 Recommendation
    if zone_counts:
        avg = total / len(zone_counts)
        for zone, count in zone_counts.items():
            if count > 1.5 * avg:
                insights['recommendation'] = f"💡 Increase green time for {zone}"
                break

    # 🚗 Vehicle Type Insight
    class_dist = stats.get('class_distribution', {})
    if class_dist:
        top_class = max(class_dist, key=class_dist.get)
        insights['vehicle_type'] = f"🚗 Most common vehicle: {top_class}"

    return insights

def process_video(session_id):
    """Main video processing function with enhanced tracking"""
    session = sessions.get(session_id)
    if not session:
        return {"error": "Session not found"}
    
    video_path = session['video_path']
    zones_data = session['zones']
    model_size = session.get('model_size', 640)
    confidence = session.get('confidence', 0.5)
    skip_frames = session.get('skip_frames', False)
    
    print(f"\n{'='*60}")
    print(f"Starting Enhanced Video Processing")
    print(f"Session: {session_id}")
    print(f"Video: {video_path}")
    print(f"Zones: {len(zones_data)}")
    print(f"Config: Model={model_size}px, Confidence={confidence}")
    print(f"{'='*60}\n")
    
    # Parse zones
    zones = []
    zone_names = {}
    zone_colors = {}
    
    for i, zone in enumerate(zones_data):
        points = [(p['x'], p['y']) for p in zone['points']]
        zones.append(Polygon(points))
        zone_names[i] = zone['name']
        zone_colors[i] = zone['color']
        print(f"Zone {i}: {zone['name']} ({len(points)} points)")
    
    # Load YOLO model
    print("\nLoading YOLO model...")
    model = YOLO('yolov8n.pt')
    
    # Open video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"error": "Could not open video"}
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames\n")
    
    # Setup output video
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{session_id}_output.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    # Initialize enhanced tracker
    tracker = EnhancedVehicleTracker(zones, zone_names)
    
    frame_count = 0
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    print("Processing frames...")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        if skip_frames and frame_count % 2 == 0:
            out.write(frame)
            continue
        
        if frame_count % 30 == 0:
            timestamp = extract_timestamp_from_frame(frame)
        
        # Run YOLOv8 with tracking
        results = model.track(
            frame, persist=True, conf=confidence,
            imgsz=model_size, classes=[2, 3, 5, 7], verbose=False
        )
        
        # Draw zones
        overlay = frame.copy()
        for i, polygon in enumerate(zones):
            pts = np.array(list(polygon.exterior.coords), dtype=np.int32)
            color_hex = zone_colors[i].lstrip('#')
            color_bgr = tuple(int(color_hex[j:j+2], 16) for j in (4, 2, 0))
            cv2.polylines(overlay, [pts], True, color_bgr, 3)
            cv2.fillPoly(overlay, [pts], color_bgr)
            
            centroid = polygon.centroid
            cv2.putText(overlay, zone_names[i],
                       (int(centroid.x), int(centroid.y)),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        frame = cv2.addWeighted(overlay, 0.3, frame, 0.7, 0)
        
        # Process detections
        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            classes = results[0].boxes.cls.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, cls, conf in zip(boxes, track_ids, classes, confidences):
                class_name = model.names[cls]
                tracker.update(track_id, box, class_name, timestamp, frame_count)
                
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"ID:{track_id} {class_name} {conf:.2f}"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        cv2.putText(frame, f"Frame: {frame_count}/{total_frames}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        out.write(frame)
        
        if frame_count % 100 == 0:
            stats = tracker.get_statistics()
            print(f"Progress: {frame_count/total_frames*100:.1f}% | "
                  f"Vehicles: {stats['total_vehicles']} | "
                  f"Entries: {stats['total_zone_entries']} | "
                  f"Transitions: {stats['total_transitions']}")
    
    cap.release()
    out.release()
    
    # Finalize tracking
    tracker.finalize_tracking()
    # ✅ ALWAYS compute stats at the end
    stats = tracker.get_statistics()
    # Print final stats
    # Generate insights
    insights = generate_insights(
        stats,
        tracker.zone_transitions,
        tracker.vehicle_summaries
    )    
    print(f"\n{'='*60}")
    print(f"Processing Complete!")
    print(f"Total Vehicles: {stats['total_vehicles']}")
    print(f"Zone Entries: {stats['total_zone_entries']}")
    print(f"Zone Transitions: {stats['total_transitions']}")
    print(f"Class Distribution: {stats['class_distribution']}")
    print(f"Direction Distribution: {stats['direction_distribution']}")
    print(f"{'='*60}\n")
    
    # Convert video
    h264_path = os.path.join(app.config['OUTPUT_FOLDER'], f"{session_id}_output_h264.mp4")
    if convert_to_h264(output_path, h264_path):
        output_path = h264_path
    
    # Save all reports
    report_paths = tracker.save_all_reports(session_id, app.config['OUTPUT_FOLDER'])

    # Update session
    session['output_video'] = output_path
    session['processed'] = True
    session['statistics'] = stats
    session['reports'] = report_paths
    session['insights'] = insights    
    return {
        "success": True,
        "output_video": output_path,
        "statistics": stats,
        "reports": report_paths,
        "insights": insights
    }


# Routes (same as before but updated)
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({"error": "No video file provided"}), 400
    
    file = request.files['video']
    if file.filename == '' or not allowed_file(file.filename):
        return jsonify({"error": "Invalid file"}), 400
    
    session_id = str(uuid.uuid4())
    filename = secure_filename(file.filename)
    video_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{session_id}_{filename}")
    file.save(video_path)
    
    cap = cv2.VideoCapture(video_path)
    ret, frame = cap.read()
    if not ret:
        cap.release()
        return jsonify({"error": "Could not read video"}), 400
    
    frame_path = os.path.join(app.config['TEMP_FOLDER'], f"{session_id}_frame.jpg")
    cv2.imwrite(frame_path, frame)
    
    video_info = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': int(cap.get(cv2.CAP_PROP_FPS)),
        'total_frames': int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    }
    cap.release()
    
    sessions[session_id] = {
        'video_path': video_path,
        'frame_path': frame_path,
        'video_info': video_info,
        'model_size': int(request.form.get('model_size', 640)),
        'confidence': float(request.form.get('confidence', 0.5)),
        'skip_frames': request.form.get('skip_frames') == 'true'
    }
    
    return jsonify({
        'session_id': session_id,
        'frame_url': f'/temp/{session_id}_frame.jpg',
        'video_info': video_info
    })


@app.route('/save_zones', methods=['POST'])
def save_zones():
    data = request.json
    session_id = data.get('session_id')
    zones = data.get('zones')
    
    if session_id not in sessions:
        return jsonify({"error": "Invalid session"}), 400
    
    sessions[session_id]['zones'] = zones
    return jsonify({"success": True})


@app.route('/process', methods=['POST'])
def process():
    data = request.json
    session_id = data.get('session_id')
    
    if session_id not in sessions:
        return jsonify({"error": "Invalid session"}), 400
    
    if 'zones' not in sessions[session_id]:
        return jsonify({"error": "No zones defined"}), 400
    
    result = process_video(session_id)
    return jsonify(result)


@app.route('/results/<session_id>')
def results(session_id):
    if session_id not in sessions:
        return "Session not found", 404
    
    session = sessions[session_id]
    if not session.get('processed'):
        return "Processing not complete", 400
    
    return render_template('results.html', session_id=session_id, session=session)


@app.route('/download/<session_id>/<file_type>')
def download(session_id, file_type):
    if session_id not in sessions:
        return "Session not found", 404
    
    session = sessions[session_id]
    reports = session.get('reports', {})
    
    file_map = {
        'video': session.get('output_video'),
        'excel': reports.get('excel_report'),
        'detections': reports.get('all_detections'),
        'entries': reports.get('zone_entries'),
        'transitions': reports.get('zone_transitions'),
        'summaries': reports.get('vehicle_summaries')
    }
    
    filepath = file_map.get(file_type)
    if not filepath or not os.path.exists(filepath):
        return "File not found", 404
    
    return send_file(filepath, as_attachment=True)


@app.route('/temp/<filename>')
def serve_temp(filename):
    return send_file(os.path.join(app.config['TEMP_FOLDER'], filename))


@app.route('/outputs/<filename>')
def serve_output(filename):
    return send_file(os.path.join(app.config['OUTPUT_FOLDER'], filename))


if __name__ == '__main__':
    print("\n" + "="*60)
    print("Enhanced Traffic Analysis Dashboard")
    print("="*60)
    
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        print(f"✓ FFmpeg: {ffmpeg}")
    else:
        print("⚠ FFmpeg not found")
    
    print("="*60 + "\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)