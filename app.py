import cv2
import mediapipe as mp
import numpy as np
from collections import deque
import os
import datetime
import math
import json
import csv
from scipy.signal import savgol_filter, find_peaks
from scipy import stats
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from pathlib import Path
import warnings
import sys
import traceback
import threading
import time
from flask import Flask, render_template, jsonify, request, Response
import base64
from io import BytesIO
import uuid

warnings.filterwarnings("ignore")

# Fix matplotlib backend for better compatibility
matplotlib.use('Agg')
plt.ioff()  # Turn off interactive mode

# Set dark style for plots
plt.style.use('dark_background')

# MediaPipe helpers
mp_drawing = mp.solutions.drawing_utils
mp_pose = mp.solutions.pose
mp_selfie = mp.solutions.selfie_segmentation

# Flask app
app = Flask(__name__)
app.secret_key = 'lateral_raise_competition_secret_key_2024'

# Global variables
tracking_active = False
user_name = ""
current_folder = ""
video_writer_normal = None
video_writer_mesh = None
camera_active = False
cap = None
current_frame = None
current_mesh_frame = None

# Trajectory tracking
trajectory_buffer_size = 150
left_wrist_trajectory = deque(maxlen=trajectory_buffer_size)
right_wrist_trajectory = deque(maxlen=trajectory_buffer_size)
trajectory_colors = []

# Modern Terminal Colors
COLORS = {
    'primary': (0, 255, 0),        # Bright Green
    'secondary': (0, 200, 0),      # Medium Green
    'accent': (50, 255, 50),       # Light Green
    'warning': (255, 255, 0),      # Yellow
    'danger': (255, 50, 50),       # Red
    'info': (0, 255, 255),         # Cyan
    'white': (255, 255, 255),      # White
    'black': (0, 0, 0),            # Black
    'trajectory_start': (0, 255, 0),    # Green for start
    'trajectory_mid': (255, 255, 0),    # Yellow for middle
    'trajectory_end': (255, 100, 0)     # Orange for end
}

# Enhanced data structures for comprehensive tracking
class RepData:
    def __init__(self):
        self.rep_number = 0
        self.start_frame = 0
        self.peak_frame = 0
        self.end_frame = 0
        self.start_time = 0.0
        self.peak_time = 0.0
        self.end_time = 0.0
        self.rep_duration = 0.0
        self.up_phase_duration = 0.0
        self.down_phase_duration = 0.0
        self.tempo_ratio = 0.0

        # Raw measurements per frame
        self.frame_data = []
        self.left_angles = []
        self.right_angles = []
        self.avg_angles = []
        self.timestamps = []
        self.torso_tilts = []
        self.shoulder_elevations = []
        self.elbow_angles_left = []
        self.elbow_angles_right = []
        self.head_tilts = []
        self.wrist_positions = []
        
        # Trajectory data
        self.left_wrist_trajectory = []
        self.right_wrist_trajectory = []
        self.trajectory_smoothness = 0.0
        self.trajectory_deviation = 0.0
        self.movement_velocity_profile = []
        self.acceleration_profile = []
        
        # Movement timing
        self.time_between_reps = 0.0
        self.movement_speed_category = "normal"
        self.is_rushed = False
        
        # Risk factors
        self.posture_risk_score = 0.0
        self.injury_risk_factors = []
        
        # Computed metrics
        self.rom_peak_angle = 0.0
        self.rom_min_angle = 0.0
        self.rom_total = 0.0
        self.symmetry_diff = 0.0
        self.torso_lean_max = 0.0
        self.smoothness_index = 0.0
        self.rep_duration_cv = 0.0
        self.elbow_angle_avg = 0.0
        self.arm_path_deviation = 0.0
        self.scapular_control_score = 0.0
        self.end_range_stability = 0.0
        self.peak_hold_time = 0.0
        self.rebound_detected = False
        self.head_tilt_max = 0.0
        self.shoulder_shrug_percent = 0.0
        self.elbow_hyperextension = False
        
        # Individual scores (0-1 scale)
        self.score_rom = 0.0
        self.score_symmetry = 0.0
        self.score_tempo = 0.0
        self.score_rep_duration = 0.0
        self.score_torso_stability = 0.0
        self.score_smoothness = 0.0
        self.score_elbow_position = 0.0
        self.score_arm_path = 0.0
        self.score_scapular = 0.0
        self.score_end_range = 0.0
        self.score_trajectory = 0.0
        
        # Final weighted score
        self.rep_total_score = 0.0
        self.confidence = 1.0
        self.warnings = []
        self.form_grade = "A"

class SessionData:
    def __init__(self):
        self.user_name = ""
        self.start_time = datetime.datetime.now()
        self.reps = []
        self.frame_data = []
        self.session_stats = {}
        self.shoulder_width = 0.0
        self.baseline_torso_angle = 0.0
        self.baseline_hip_y = 0.0
        self.rep_durations = []
        self.last_rep_end_time = 0.0
        self.rest_periods = []
        self.calibration_data = {}
        
        # Session-level trajectory analysis
        self.overall_trajectory_consistency = 0.0
        self.dominant_movement_patterns = []
        
        # Session risk analysis
        self.session_risk_level = "low"
        self.total_warning_count = 0
        self.fatigue_indicators = []

    def add_frame_data(self, frame_num, timestamp, landmarks_dict):
        self.frame_data.append({
            'frame': frame_num,
            'timestamp': timestamp,
            **landmarks_dict
        })

class CompetitionManager:
    def __init__(self):
        self.participants = []
        self.current_participant_index = -1
        self.leaderboard = []
        self.competition_name = "Lateral_Raise_Elite_Challenge"
        self.competition_folder = ""
        self.competition_start_time = datetime.datetime.now()
        
    def add_participant(self, name):
        """Add a new participant to the competition"""
        # Generate unique ID for the participant
        participant_id = f"{name}_{datetime.datetime.now().strftime('%H%M%S')}_{str(uuid.uuid4())[:8]}"
        
        # Create participant folder
        participant_folder = os.path.join(self.competition_folder, f"{name.replace(' ', '_')}_{datetime.datetime.now().strftime('%H%M%S')}")
        os.makedirs(participant_folder, exist_ok=True)
        
        participant = {
            'id': participant_id,
            'name': name,
            'folder': participant_folder,
            'session_data': None,
            'completed': False,
            'final_score': 0,
            'rep_count': 0,
            'start_time': None,
            'end_time': None,
            'join_time': datetime.datetime.now(),
            'form_grade': 'N/A'
        }
        self.participants.append(participant)
        
        # Make this participant current
        self.current_participant_index = len(self.participants) - 1
            
        debug_print(f"New participant added: {name}")
        return participant
    
    def get_current_participant(self):
        """Get current participant"""
        if 0 <= self.current_participant_index < len(self.participants):
            return self.participants[self.current_participant_index]
        return None
    
    def complete_current_participant(self, session_data):
        """Mark current participant as completed and calculate final score"""
        current = self.get_current_participant()
        if current:
            current['completed'] = True
            current['session_data'] = session_data
            current['end_time'] = datetime.datetime.now()
            
            # Calculate final score and grade
            if session_data.reps:
                scores = [rep.rep_total_score for rep in session_data.reps]
                current['final_score'] = np.mean(scores)
                current['rep_count'] = len(session_data.reps)
                
                # Calculate grade
                avg_score = current['final_score']
                if avg_score >= 90: current['form_grade'] = 'A+'
                elif avg_score >= 85: current['form_grade'] = 'A'
                elif avg_score >= 80: current['form_grade'] = 'A-'
                elif avg_score >= 75: current['form_grade'] = 'B+'
                elif avg_score >= 70: current['form_grade'] = 'B'
                elif avg_score >= 65: current['form_grade'] = 'B-'
                elif avg_score >= 60: current['form_grade'] = 'C+'
                elif avg_score >= 55: current['form_grade'] = 'C'
                else: current['form_grade'] = 'F'
            else:
                current['final_score'] = 0
                current['rep_count'] = 0
                current['form_grade'] = 'F'
            
            # Generate visualizations
            self.generate_participant_analysis(current)
            
            self.update_leaderboard()
            debug_print(f"Participant completed: {current['name']} - Score: {current['final_score']:.1f} Grade: {current['form_grade']}")
            return current
        return None
    
    def update_leaderboard(self):
        """Update the leaderboard with current scores"""
        completed_participants = [p for p in self.participants if p['completed'] and p['final_score'] > 0]
        self.leaderboard = sorted(completed_participants, 
                                 key=lambda x: x['final_score'], 
                                 reverse=True)
    
    def get_leaderboard_data(self):
        """Get leaderboard data for web display"""
        if not self.leaderboard:
            return []
        
        leaderboard_data = []
        for i, participant in enumerate(self.leaderboard[:10]):
            rank_symbol = ""
            if i == 0: rank_symbol = "👑"
            elif i == 1: rank_symbol = "🥈"
            elif i == 2: rank_symbol = "🥉"
            else: rank_symbol = f"#{i+1}"
            
            leaderboard_data.append({
                'rank': rank_symbol,
                'name': participant['name'],
                'score': participant['final_score'],
                'grade': participant['form_grade'],
                'rep_count': participant['rep_count']
            })
        
        return leaderboard_data
    
    def generate_participant_analysis(self, participant):
        """Generate analysis plots for participant"""
        try:
            if not participant['session_data'] or not participant['session_data'].reps:
                return
            
            session = participant['session_data']
            plots_folder = os.path.join(participant['folder'], 'plots')
            os.makedirs(plots_folder, exist_ok=True)
            
            # Plot 1: Rep scores over time
            self.plot_rep_scores(session, plots_folder)
            
            # Plot 2: ROM analysis
            self.plot_rom_analysis(session, plots_folder)
            
            # Plot 3: Form metrics radar
            self.plot_form_radar(session, plots_folder)
            
            # Plot 4: Trajectory visualization
            self.plot_trajectory_analysis(session, plots_folder)
            
            debug_print(f"Analysis plots generated for {participant['name']}")
            
        except Exception as e:
            debug_print(f"Error generating plots: {e}")
    
    def plot_rep_scores(self, session, plots_folder):
        """Plot rep scores over time"""
        if not session.reps:
            return
            
        rep_numbers = [rep.rep_number for rep in session.reps]
        scores = [rep.rep_total_score for rep in session.reps]
        
        plt.figure(figsize=(12, 6), facecolor='black')
        plt.plot(rep_numbers, scores, 'o-', color='#00ff00', linewidth=2, markersize=8)
        plt.fill_between(rep_numbers, scores, alpha=0.3, color='#00ff00')
        plt.title('Rep Scores Over Time', color='white', fontsize=16, fontweight='bold')
        plt.xlabel('Rep Number', color='white', fontsize=12)
        plt.ylabel('Score', color='white', fontsize=12)
        plt.grid(True, color='#333333', alpha=0.7)
        plt.ylim(0, 100)
        
        # Add grade lines
        grades = [90, 80, 70, 60]
        grade_labels = ['A', 'B', 'C', 'D']
        for grade, label in zip(grades, grade_labels):
            plt.axhline(y=grade, color='#666666', linestyle='--', alpha=0.5)
            plt.text(rep_numbers[0], grade + 1, f'Grade {label}', color='white', fontsize=10)
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_folder, 'rep_scores.png'), facecolor='black', dpi=100)
        plt.close()
    
    def plot_rom_analysis(self, session, plots_folder):
        """Plot ROM analysis"""
        if not session.reps:
            return
            
        rep_numbers = [rep.rep_number for rep in session.reps]
        rom_values = [rep.rom_total for rep in session.reps]
        left_max = [max(rep.left_angles) if rep.left_angles else 0 for rep in session.reps]
        right_max = [max(rep.right_angles) if rep.right_angles else 0 for rep in session.reps]
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), facecolor='black')
        
        # ROM progression
        ax1.plot(rep_numbers, rom_values, 'o-', color='#00ff00', linewidth=2, markersize=6, label='Total ROM')
        ax1.axhline(y=85, color='#ffff00', linestyle='--', alpha=0.7, label='Ideal ROM (85°)')
        ax1.set_title('Range of Motion Analysis', color='white', fontsize=14, fontweight='bold')
        ax1.set_ylabel('ROM (degrees)', color='white', fontsize=12)
        ax1.grid(True, color='#333333', alpha=0.7)
        ax1.legend()
        ax1.tick_params(colors='white')
        
        # Bilateral comparison
        ax2.plot(rep_numbers, left_max, 'o-', color='#00ffff', linewidth=2, markersize=6, label='Left Arm')
        ax2.plot(rep_numbers, right_max, 'o-', color='#ff8800', linewidth=2, markersize=6, label='Right Arm')
        ax2.set_title('Bilateral Symmetry', color='white', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Rep Number', color='white', fontsize=12)
        ax2.set_ylabel('Peak Angle (degrees)', color='white', fontsize=12)
        ax2.grid(True, color='#333333', alpha=0.7)
        ax2.legend()
        ax2.tick_params(colors='white')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_folder, 'rom_analysis.png'), facecolor='black', dpi=100)
        plt.close()
    
    def plot_form_radar(self, session, plots_folder):
        """Plot form metrics radar chart"""
        if not session.reps:
            return
            
        # Average scores across all reps
        avg_rep = session.reps[-1] if session.reps else None
        if not avg_rep:
            return
            
        metrics = ['ROM', 'Symmetry', 'Tempo', 'Stability', 'Smoothness', 'Trajectory']
        values = [
            avg_rep.score_rom * 100,
            avg_rep.score_symmetry * 100,
            avg_rep.score_tempo * 100,
            avg_rep.score_torso_stability * 100,
            avg_rep.score_smoothness * 100,
            avg_rep.score_trajectory * 100
        ]
        
        # Radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        values += values[:1]  # Complete the circle
        angles = np.concatenate((angles, [angles[0]]))
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'), facecolor='black')
        ax.plot(angles, values, 'o-', linewidth=2, color='#00ff00', markersize=8)
        ax.fill(angles, values, alpha=0.25, color='#00ff00')
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, color='white', fontsize=12)
        ax.set_ylim(0, 100)
        ax.set_title('Form Analysis Radar', color='white', fontsize=16, fontweight='bold', pad=20)
        ax.grid(True, color='#333333', alpha=0.7)
        ax.tick_params(colors='white')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_folder, 'form_radar.png'), facecolor='black', dpi=100)
        plt.close()
    
    def plot_trajectory_analysis(self, session, plots_folder):
        """Plot trajectory analysis"""
        if not session.reps or not session.reps[0].left_wrist_trajectory:
            return
            
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7), facecolor='black')
        
        # Plot trajectories for all reps
        colors = plt.cm.viridis(np.linspace(0, 1, len(session.reps)))
        
        for i, rep in enumerate(session.reps):
            if rep.left_wrist_trajectory and rep.right_wrist_trajectory:
                left_traj = np.array(rep.left_wrist_trajectory)
                right_traj = np.array(rep.right_wrist_trajectory)
                
                if len(left_traj) > 0:
                    ax1.plot(left_traj[:, 0], left_traj[:, 1], color=colors[i], alpha=0.7, linewidth=2)
                    ax2.plot(right_traj[:, 0], right_traj[:, 1], color=colors[i], alpha=0.7, linewidth=2)
        
        ax1.set_title('Left Arm Trajectory', color='white', fontsize=14, fontweight='bold')
        ax1.set_xlabel('X Position', color='white')
        ax1.set_ylabel('Y Position', color='white')
        ax1.grid(True, color='#333333', alpha=0.7)
        ax1.tick_params(colors='white')
        
        ax2.set_title('Right Arm Trajectory', color='white', fontsize=14, fontweight='bold')
        ax2.set_xlabel('X Position', color='white')
        ax2.set_ylabel('Y Position', color='white')
        ax2.grid(True, color='#333333', alpha=0.7)
        ax2.tick_params(colors='white')
        
        plt.tight_layout()
        plt.savefig(os.path.join(plots_folder, 'trajectory_analysis.png'), facecolor='black', dpi=100)
        plt.close()

# Global session data and competition manager
session_data = SessionData()
competition_manager = CompetitionManager()
frame_counter = 0
current_rep_data = None
rep_state = "idle"  # idle, up_phase, down_phase, complete

# Smoothing buffers
smoothing_window_len = 7
landmark_buffers = [deque(maxlen=smoothing_window_len) for _ in range(33)]
angle_buffer = deque(maxlen=smoothing_window_len)
angle_history = deque(maxlen=300)

# Updated scoring weights (totaling 100 points)
SCORING_WEIGHTS = {
    'ROM': 20,
    'symmetry': 15,
    'tempo': 12,
    'torso_stability': 15,
    'smoothness': 12,
    'elbow_position': 8,
    'arm_path': 8,
    'scapular': 5,
    'trajectory': 5
}

# Updated thresholds based on biomechanical principles
THRESHOLDS = {
    'rep_start': 25.0,
    'rep_peak_min': 70.0,
    'rep_end': 20.0,
    'ideal_rom_min': 70.0,
    'ideal_rom_max': 90.0,
    'ideal_tempo_ratio': 1.2,
    'ideal_rep_duration': 3.0,
    'max_symmetry_diff': 15.0,
    'max_torso_tilt': 10.0,
    'max_head_tilt': 10.0,
    'ideal_elbow_min': 160.0,
    'ideal_elbow_max': 180.0,
    'min_rep_duration': 1.5,
    'max_rep_duration': 8.0,
    'smoothness_threshold': 0.6,
    'fast_rep_threshold': 2.0,
    'slow_rep_threshold': 6.0
}

def debug_print(message):
    """Enhanced debug printing with timestamp"""
    print(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {message}")

def safe_calculate_angle_3_points(a, b, c):
    """Safely calculate angle at point b formed by points a-b-c"""
    try:
        if not all(hasattr(p, 'x') and hasattr(p, 'y') for p in [a, b, c]):
            return 0.0
            
        a = np.array([a.x, a.y])
        b = np.array([b.x, b.y])
        c = np.array([c.x, c.y])
        
        ba = a - b
        bc = c - b
        
        norm_ba = np.linalg.norm(ba)
        norm_bc = np.linalg.norm(bc)
        
        if norm_ba == 0 or norm_bc == 0:
            return 0.0
        
        cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
        cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
        angle = np.arccos(cosine_angle)
        return np.degrees(angle)
    except Exception as e:
        debug_print(f"Error in angle calculation: {e}")
        return 0.0

def calculate_shoulder_abduction_from_vertical(shoulder, elbow):
    """Calculate shoulder abduction angle from vertical (improved method)"""
    try:
        if not all(hasattr(p, 'x') and hasattr(p, 'y') for p in [shoulder, elbow]):
            return 0.0
            
        shoulder_pt = np.array([shoulder.x, shoulder.y])
        elbow_pt = np.array([elbow.x, elbow.y])

        # Vector from shoulder to elbow
        arm_vector = elbow_pt - shoulder_pt
        # Vertical reference vector (downward)
        vertical_vector = np.array([0, 1])

        dot_product = np.dot(arm_vector, vertical_vector)
        magnitude_arm = np.linalg.norm(arm_vector)

        if magnitude_arm == 0:
            return 0

        cos_angle = dot_product / magnitude_arm
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(abs(cos_angle))
        angle_deg = math.degrees(angle_rad)
        
        # Return abduction angle (0° = arm down, 90° = arm horizontal)
        return 90 - angle_deg if arm_vector[1] > 0 else 90 + angle_deg
    except Exception as e:
        debug_print(f"Error in shoulder abduction calculation: {e}")
        return 0.0

def calculate_torso_tilt_from_vertical(left_shoulder, right_shoulder, left_hip, right_hip):
    """Calculate torso tilt angle from true vertical"""
    try:
        if not all(hasattr(p, 'x') and hasattr(p, 'y') for p in [left_shoulder, right_shoulder, left_hip, right_hip]):
            return 0.0
            
        shoulder_mid = np.array([(left_shoulder.x + right_shoulder.x)/2, 
                               (left_shoulder.y + right_shoulder.y)/2])
        hip_mid = np.array([(left_hip.x + right_hip.x)/2, 
                           (left_hip.y + right_hip.y)/2])

        torso_vector = shoulder_mid - hip_mid
        vertical_vector = np.array([0, -1])  # Upward vertical

        dot_product = np.dot(torso_vector, vertical_vector)
        magnitude_torso = np.linalg.norm(torso_vector)

        if magnitude_torso == 0:
            return 0

        cos_angle = dot_product / magnitude_torso
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        return abs(math.degrees(angle_rad))
    except Exception as e:
        debug_print(f"Error in torso tilt calculation: {e}")
        return 0.0

def calculate_elbow_extension_angle(shoulder, elbow, wrist):
    """Calculate elbow extension angle (should be 160-180° for proper lateral raise)"""
    try:
        return safe_calculate_angle_3_points(shoulder, elbow, wrist)
    except Exception as e:
        debug_print(f"Error in elbow angle calculation: {e}")
        return 170.0  # Default to good position

def calculate_trajectory_smoothness(trajectory_points):
    """Calculate trajectory smoothness using improved path deviation"""
    try:
        if len(trajectory_points) < 5:
            return 0.5
        
        points = np.array(trajectory_points)
        if points.size == 0:
            return 0.5
            
        # Calculate path length vs straight-line distance
        path_length = np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        straight_distance = np.linalg.norm(points[-1] - points[0])
        
        if straight_distance == 0:
            return 0.5
            
        efficiency = straight_distance / path_length
        smoothness = min(1.0, efficiency * 2)  # Scale to 0-1
        
        return smoothness
    except Exception as e:
        debug_print(f"Error in trajectory smoothness calculation: {e}")
        return 0.5

def calculate_movement_smoothness_from_angles(angles):
    """Calculate movement smoothness from angular velocity"""
    try:
        if len(angles) < 5:
            return 0.5
        
        # Calculate angular velocity and acceleration
        velocities = np.diff(angles)
        accelerations = np.diff(velocities)
        
        # Smoothness based on acceleration variance
        accel_variance = np.var(accelerations)
        smoothness = max(0, 1 - (accel_variance / 100))  # Scale appropriately
        
        return smoothness
    except Exception as e:
        debug_print(f"Error in movement smoothness calculation: {e}")
        return 0.5

def calculate_scapular_control_score(shoulder_elevation_data):
    """Assess scapular control based on shoulder elevation patterns"""
    try:
        if not shoulder_elevation_data:
            return 0.7  # Neutral score
            
        elevation_range = max(shoulder_elevation_data) - min(shoulder_elevation_data)
        
        # Good scapular control = minimal excessive elevation
        if elevation_range < 3:
            return 1.0
        elif elevation_range < 6:
            return 0.8
        elif elevation_range < 10:
            return 0.6
        else:
            return 0.4
            
    except Exception as e:
        debug_print(f"Error in scapular control calculation: {e}")
        return 0.7

def process_frame_data(landmarks, frame_counter, timestamp):
    """Process frame-level data and extract all metrics with improved calculations"""
    frame_metrics = {}
    
    try:
        # Check if we have enough landmarks
        required_landmarks = [
            mp_pose.PoseLandmark.LEFT_SHOULDER.value,
            mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
            mp_pose.PoseLandmark.LEFT_ELBOW.value,
            mp_pose.PoseLandmark.RIGHT_ELBOW.value,
            mp_pose.PoseLandmark.LEFT_WRIST.value,
            mp_pose.PoseLandmark.RIGHT_WRIST.value,
            mp_pose.PoseLandmark.LEFT_HIP.value,
            mp_pose.PoseLandmark.RIGHT_HIP.value,
            mp_pose.PoseLandmark.NOSE.value
        ]
        
        if not landmarks or len(landmarks) <= max(required_landmarks):
            return get_default_frame_metrics()
        
        # Extract landmarks safely
        left_shoulder = landmarks[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        left_elbow = landmarks[mp_pose.PoseLandmark.LEFT_ELBOW.value]
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
        
        right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
        
        nose = landmarks[mp_pose.PoseLandmark.NOSE.value]
        
        # Check visibility
        visibility_threshold = 0.6
        if any(lm.visibility < visibility_threshold for lm in [left_shoulder, right_shoulder, left_elbow, right_elbow]):
            return get_default_frame_metrics()
        
        # Calculate improved metrics
        left_abduction = calculate_shoulder_abduction_from_vertical(left_shoulder, left_elbow)
        right_abduction = calculate_shoulder_abduction_from_vertical(right_shoulder, right_elbow)
        avg_abduction = (left_abduction + right_abduction) / 2
        
        torso_tilt = calculate_torso_tilt_from_vertical(left_shoulder, right_shoulder, left_hip, right_hip)
        head_tilt = calculate_head_tilt(nose, left_shoulder, right_shoulder)
        
        elbow_angle_left = calculate_elbow_extension_angle(left_shoulder, left_elbow, left_wrist)
        elbow_angle_right = calculate_elbow_extension_angle(right_shoulder, right_elbow, right_wrist)
        
        # Shoulder elevation from baseline
        shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2
        if session_data.baseline_hip_y == 0:
            session_data.baseline_hip_y = (left_hip.y + right_hip.y) / 2
        
        shoulder_elevation = abs(shoulder_mid_y - session_data.baseline_hip_y) * 100
        
        # Wrist positions for trajectory
        wrist_pos_left = (left_wrist.x, left_wrist.y)
        wrist_pos_right = (right_wrist.x, right_wrist.y)
        
        frame_metrics.update({
            'left_shoulder_angle': left_abduction,
            'right_shoulder_angle': right_abduction,
            'avg_shoulder_angle': avg_abduction,
            'torso_tilt': torso_tilt,
            'head_tilt': head_tilt,
            'shoulder_elevation': shoulder_elevation,
            'elbow_angle_left': elbow_angle_left,
            'elbow_angle_right': elbow_angle_right,
            'wrist_pos_left': wrist_pos_left,
            'wrist_pos_right': wrist_pos_right,
            'visibility_score': np.mean([lm.visibility for lm in [left_shoulder, right_shoulder, left_elbow, right_elbow]]),
            'timestamp': timestamp
        })
        
        session_data.add_frame_data(frame_counter, timestamp, frame_metrics)
        
    except Exception as e:
        debug_print(f"Error processing frame data: {e}")
        frame_metrics = get_default_frame_metrics()
    
    return frame_metrics

def calculate_head_tilt(nose, left_shoulder, right_shoulder):
    """Calculate head tilt from shoulder line"""
    try:
        if not all(hasattr(p, 'x') and hasattr(p, 'y') for p in [nose, left_shoulder, right_shoulder]):
            return 0.0
            
        nose_pt = np.array([nose.x, nose.y])
        shoulder_mid = np.array([(left_shoulder.x + right_shoulder.x)/2,
                               (left_shoulder.y + right_shoulder.y)/2])
        
        head_vector = nose_pt - shoulder_mid
        vertical_vector = np.array([0, -1])
        
        dot_product = np.dot(head_vector, vertical_vector)
        magnitude_head = np.linalg.norm(head_vector)
        
        if magnitude_head == 0:
            return 0
            
        cos_angle = dot_product / magnitude_head
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle_rad = np.arccos(cos_angle)
        return abs(math.degrees(angle_rad))
    except Exception as e:
        debug_print(f"Error in head tilt calculation: {e}")
        return 0.0

def get_default_frame_metrics():
    """Return default frame metrics when calculation fails"""
    return {
        'left_shoulder_angle': 0,
        'right_shoulder_angle': 0,
        'avg_shoulder_angle': 0,
        'torso_tilt': 0,
        'head_tilt': 0,
        'shoulder_elevation': 0,
        'elbow_angle_left': 170,
        'elbow_angle_right': 170,
        'wrist_pos_left': (0, 0),
        'wrist_pos_right': (0, 0),
        'visibility_score': 0,
        'timestamp': 0
    }

def update_rep_state(avg_angle, timestamp, frame_metrics):
    """Update rep state machine and handle rep detection"""
    global rep_state, current_rep_data
    
    try:
        if rep_state == "idle":
            if avg_angle > THRESHOLDS['rep_start']:
                rep_state = "up_phase"
                current_rep_data = RepData()
                current_rep_data.start_time = timestamp
                current_rep_data.rep_number = len(session_data.reps) + 1
                current_rep_data.frame_data.append(frame_metrics.copy())
                
                if session_data.last_rep_end_time > 0:
                    current_rep_data.time_between_reps = timestamp - session_data.last_rep_end_time
                    session_data.rest_periods.append(current_rep_data.time_between_reps)
                
                debug_print(f"Rep {current_rep_data.rep_number} started! Angle: {avg_angle:.1f}°")
        
        elif rep_state == "up_phase":
            if current_rep_data:
                current_rep_data.frame_data.append(frame_metrics.copy())
                if avg_angle > THRESHOLDS['rep_peak_min']:
                    if len(current_rep_data.frame_data) >= 5:
                        recent_angles = [f.get('avg_shoulder_angle', 0) for f in current_rep_data.frame_data[-5:]]
                        if len(recent_angles) >= 3:
                            # Check for peak detection (angle plateaus or starts decreasing)
                            if (recent_angles[-1] >= recent_angles[-2] >= recent_angles[-3]) or \
                               (recent_angles[-2] >= recent_angles[-1] and recent_angles[-2] >= recent_angles[-3]):
                                current_rep_data.peak_time = timestamp
                                rep_state = "down_phase"
                                debug_print(f"Rep {current_rep_data.rep_number} peak reached! Peak angle: {max(recent_angles):.1f}°")
        
        elif rep_state == "down_phase":
            if current_rep_data:
                current_rep_data.frame_data.append(frame_metrics.copy())
                if avg_angle < THRESHOLDS['rep_end']:
                    current_rep_data.end_time = timestamp
                    session_data.last_rep_end_time = timestamp
                    rep_state = "complete"
                    debug_print(f"Rep {current_rep_data.rep_number} completed! Duration: {current_rep_data.end_time - current_rep_data.start_time:.2f}s")
                    
                    process_completed_rep()
                    rep_state = "idle"
                    current_rep_data = None
                    
    except Exception as e:
        debug_print(f"Error in rep state update: {e}")

def process_completed_rep():
    """Process completed rep and calculate all metrics with improved algorithms"""
    global current_rep_data
    
    if not current_rep_data or not current_rep_data.frame_data:
        return
    
    try:
        # Extract data from frame data
        for frame in current_rep_data.frame_data:
            current_rep_data.left_angles.append(frame.get('left_shoulder_angle', 0))
            current_rep_data.right_angles.append(frame.get('right_shoulder_angle', 0))
            current_rep_data.avg_angles.append(frame.get('avg_shoulder_angle', 0))
            current_rep_data.timestamps.append(frame.get('timestamp', 0))
            current_rep_data.torso_tilts.append(frame.get('torso_tilt', 0))
            current_rep_data.head_tilts.append(frame.get('head_tilt', 0))
            current_rep_data.shoulder_elevations.append(frame.get('shoulder_elevation', 0))
            current_rep_data.elbow_angles_left.append(frame.get('elbow_angle_left', 170))
            current_rep_data.elbow_angles_right.append(frame.get('elbow_angle_right', 170))
            current_rep_data.left_wrist_trajectory.append(frame.get('wrist_pos_left', (0, 0)))
            current_rep_data.right_wrist_trajectory.append(frame.get('wrist_pos_right', (0, 0)))
        
        # Calculate timing metrics
        current_rep_data.rep_duration = current_rep_data.end_time - current_rep_data.start_time
        current_rep_data.up_phase_duration = current_rep_data.peak_time - current_rep_data.start_time
        current_rep_data.down_phase_duration = current_rep_data.end_time - current_rep_data.peak_time
        
        if current_rep_data.up_phase_duration > 0:
            current_rep_data.tempo_ratio = current_rep_data.down_phase_duration / current_rep_data.up_phase_duration
        
        # ROM calculations
        if current_rep_data.avg_angles:
            current_rep_data.rom_peak_angle = max(current_rep_data.avg_angles)
            current_rep_data.rom_min_angle = min(current_rep_data.avg_angles)
            current_rep_data.rom_total = current_rep_data.rom_peak_angle - current_rep_data.rom_min_angle
        
        # Bilateral symmetry
        if current_rep_data.left_angles and current_rep_data.right_angles:
            left_max = max(current_rep_data.left_angles)
            right_max = max(current_rep_data.right_angles)
            current_rep_data.symmetry_diff = abs(left_max - right_max)
        
        # Stability metrics
        if current_rep_data.torso_tilts:
            current_rep_data.torso_lean_max = max(current_rep_data.torso_tilts)
        if current_rep_data.head_tilts:
            current_rep_data.head_tilt_max = max(current_rep_data.head_tilts)
        if current_rep_data.shoulder_elevations:
            current_rep_data.shoulder_shrug_percent = max(current_rep_data.shoulder_elevations)
        
        # Movement quality
        current_rep_data.smoothness_index = calculate_movement_smoothness_from_angles(current_rep_data.avg_angles)
        current_rep_data.trajectory_smoothness = calculate_trajectory_smoothness(current_rep_data.left_wrist_trajectory)
        
        # Elbow assessment
        all_elbow_angles = current_rep_data.elbow_angles_left + current_rep_data.elbow_angles_right
        if all_elbow_angles:
            current_rep_data.elbow_angle_avg = np.mean(all_elbow_angles)
            # Check for hyperextension (>185°) or excessive bending (<140°)
            current_rep_data.elbow_hyperextension = any(angle > 185 for angle in all_elbow_angles)
        
        # Scapular control
        current_rep_data.scapular_control_score = calculate_scapular_control_score(current_rep_data.shoulder_elevations)
        
        # Calculate all scores
        current_rep_data = calculate_improved_rep_scores(current_rep_data, session_data)
        
        # Add to session
        session_data.rep_durations.append(current_rep_data.rep_duration)
        session_data.reps.append(current_rep_data)
        
        debug_print(f"Rep {current_rep_data.rep_number} analyzed:")
        debug_print(f"  Score: {current_rep_data.rep_total_score:.1f}/100 | Grade: {current_rep_data.form_grade}")
        debug_print(f"  ROM: {current_rep_data.rom_total:.1f}° | Symmetry: {current_rep_data.symmetry_diff:.1f}°")
        if current_rep_data.warnings:
            debug_print(f"  Warnings: {', '.join(current_rep_data.warnings)}")
        
    except Exception as e:
        debug_print(f"Error processing completed rep: {e}")

def calculate_improved_rep_scores(rep_data, session_data):
    """Calculate all individual scores using improved biomechanical criteria"""
    try:
        # 1. ROM Score (20 points) - Improved with optimal range
        if THRESHOLDS['ideal_rom_min'] <= rep_data.rom_total <= THRESHOLDS['ideal_rom_max']:
            rep_data.score_rom = 1.0
        elif rep_data.rom_total < THRESHOLDS['ideal_rom_min']:
            rep_data.score_rom = rep_data.rom_total / THRESHOLDS['ideal_rom_min']
        else:  # Excessive ROM
            excess = rep_data.rom_total - THRESHOLDS['ideal_rom_max']
            rep_data.score_rom = max(0.6, 1.0 - (excess / 20))  # Gentle penalty for excessive ROM
        
        # 2. Bilateral Symmetry (15 points) - More forgiving
        if rep_data.symmetry_diff <= 5:
            rep_data.score_symmetry = 1.0
        elif rep_data.symmetry_diff <= THRESHOLDS['max_symmetry_diff']:
            rep_data.score_symmetry = 1.0 - ((rep_data.symmetry_diff - 5) / 10)
        else:
            rep_data.score_symmetry = max(0.3, 1.0 - (rep_data.symmetry_diff / 20))
        
        # 3. Tempo (12 points) - Improved tempo assessment
        ideal_tempo = THRESHOLDS['ideal_tempo_ratio']
        tempo_diff = abs(rep_data.tempo_ratio - ideal_tempo)
        rep_data.score_tempo = max(0.4, 1.0 - (tempo_diff / 1.0))
        
        # 4. Torso Stability (15 points) - Updated thresholds
        if rep_data.torso_lean_max <= 5:
            rep_data.score_torso_stability = 1.0
        elif rep_data.torso_lean_max <= THRESHOLDS['max_torso_tilt']:
            rep_data.score_torso_stability = 1.0 - ((rep_data.torso_lean_max - 5) / 10)
        else:
            rep_data.score_torso_stability = max(0.2, 1.0 - (rep_data.torso_lean_max / 15))
        
        # 5. Movement Smoothness (12 points)
        rep_data.score_smoothness = max(0.3, rep_data.smoothness_index)
        
        # 6. Elbow Position (8 points) - Updated for 160-180° range
        elbow_avg = rep_data.elbow_angle_avg
        if THRESHOLDS['ideal_elbow_min'] <= elbow_avg <= THRESHOLDS['ideal_elbow_max']:
            rep_data.score_elbow_position = 1.0
        else:
            # Distance from ideal range
            if elbow_avg < THRESHOLDS['ideal_elbow_min']:
                diff = THRESHOLDS['ideal_elbow_min'] - elbow_avg
            else:
                diff = elbow_avg - THRESHOLDS['ideal_elbow_max']
            rep_data.score_elbow_position = max(0.4, 1.0 - (diff / 30))
        
        # Apply hyperextension penalty
        if rep_data.elbow_hyperextension:
            rep_data.score_elbow_position *= 0.7
        
        # 7. Arm Path Quality (8 points)
        # Based on symmetry and trajectory smoothness
        path_score = (rep_data.score_symmetry + rep_data.trajectory_smoothness) / 2
        rep_data.score_arm_path = path_score
        
        # 8. Scapular Control (5 points)
        rep_data.score_scapular = rep_data.scapular_control_score
        
        # 9. Trajectory Consistency (5 points)
        rep_data.score_trajectory = rep_data.trajectory_smoothness
        
        # Calculate final weighted score
        total_score = (
            rep_data.score_rom * SCORING_WEIGHTS['ROM'] +
            rep_data.score_symmetry * SCORING_WEIGHTS['symmetry'] +
            rep_data.score_tempo * SCORING_WEIGHTS['tempo'] +
            rep_data.score_torso_stability * SCORING_WEIGHTS['torso_stability'] +
            rep_data.score_smoothness * SCORING_WEIGHTS['smoothness'] +
            rep_data.score_elbow_position * SCORING_WEIGHTS['elbow_position'] +
            rep_data.score_arm_path * SCORING_WEIGHTS['arm_path'] +
            rep_data.score_scapular * SCORING_WEIGHTS['scapular'] +
            rep_data.score_trajectory * SCORING_WEIGHTS['trajectory']
        )
        
        rep_data.rep_total_score = min(100, max(0, total_score))
        
        # Assign grade
        score = rep_data.rep_total_score
        if score >= 90: rep_data.form_grade = 'A+'
        elif score >= 85: rep_data.form_grade = 'A'
        elif score >= 80: rep_data.form_grade = 'A-'
        elif score >= 75: rep_data.form_grade = 'B+'
        elif score >= 70: rep_data.form_grade = 'B'
        elif score >= 65: rep_data.form_grade = 'B-'
        elif score >= 60: rep_data.form_grade = 'C+'
        elif score >= 55: rep_data.form_grade = 'C'
        else: rep_data.form_grade = 'F'
        
        # Generate warnings with improved thresholds
        rep_data.warnings = []
        if rep_data.score_symmetry < 0.7:
            rep_data.warnings.append("bilateral_asymmetry")
        if rep_data.score_torso_stability < 0.7:
            rep_data.warnings.append("torso_instability")
        if rep_data.score_smoothness < 0.6:
            rep_data.warnings.append("jerky_movement")
        if rep_data.elbow_hyperextension:
            rep_data.warnings.append("elbow_hyperextension")
        if rep_data.rom_total < 60:
            rep_data.warnings.append("insufficient_rom")
        if rep_data.rom_total > 100:
            rep_data.warnings.append("excessive_rom")
        if rep_data.rep_duration < 1.5:
            rep_data.warnings.append("too_fast")
        elif rep_data.rep_duration > 6:
            rep_data.warnings.append("too_slow")
        if rep_data.score_trajectory < 0.5:
            rep_data.warnings.append("inconsistent_path")
        
    except Exception as e:
        debug_print(f"Error calculating rep scores: {e}")
        rep_data.rep_total_score = 50.0  # Default score
        rep_data.form_grade = 'C'
    
    return rep_data

def update_trajectory_visualization(landmarks, frame_width, frame_height):
    """Update trajectory buffers with current wrist positions"""
    try:
        if not landmarks or len(landmarks) <= max(mp_pose.PoseLandmark.LEFT_WRIST.value, mp_pose.PoseLandmark.RIGHT_WRIST.value):
            return
            
        left_wrist = landmarks[mp_pose.PoseLandmark.LEFT_WRIST.value]
        right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
        
        # Check visibility
        if left_wrist.visibility < 0.6 or right_wrist.visibility < 0.6:
            return
        
        left_point = (int(left_wrist.x * frame_width), int(left_wrist.y * frame_height))
        right_point = (int(right_wrist.x * frame_width), int(right_wrist.y * frame_height))
        
        # Validate points are within frame
        if (0 <= left_point[0] <= frame_width and 0 <= left_point[1] <= frame_height and
            0 <= right_point[0] <= frame_width and 0 <= right_point[1] <= frame_height):
            
            left_wrist_trajectory.append(left_point)
            right_wrist_trajectory.append(right_point)
            
            if len(trajectory_colors) >= trajectory_buffer_size:
                trajectory_colors.pop(0)
            
            progress = len(left_wrist_trajectory) / trajectory_buffer_size
            color = interpolate_color(COLORS['trajectory_start'], COLORS['trajectory_end'], progress)
            trajectory_colors.append(color)
        
    except Exception as e:
        debug_print(f"Error updating trajectory: {e}")

def interpolate_color(color1, color2, factor):
    """Interpolate between two colors"""
    try:
        return tuple(int(c1 + factor * (c2 - c1)) for c1, c2 in zip(color1, color2))
    except:
        return COLORS['white']

def draw_trajectory_path(img, trajectory, colors, thickness=2):
    """Draw trajectory path with color gradient"""
    try:
        if len(trajectory) < 2:
            return
        
        for i in range(1, len(trajectory)):
            if i < len(colors):
                color = colors[i]
            else:
                color = COLORS['trajectory_end']
            
            segment_thickness = max(1, thickness - (len(trajectory) - i) // 15)
            cv2.line(img, trajectory[i-1], trajectory[i], color, segment_thickness)
            
            if i == len(trajectory) - 1:  # Current position
                cv2.circle(img, trajectory[i], 6, COLORS['trajectory_end'], -1)
                cv2.circle(img, trajectory[i], 8, COLORS['white'], 2)
            
    except Exception as e:
        debug_print(f"Error drawing trajectory: {e}")

def setup_competition():
    """Setup competition folder"""
    try:
        # Setup competition folder
        base_dir = "competitions"
        if not os.path.exists(base_dir):
            os.makedirs(base_dir)
        
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        competition_folder = os.path.join(base_dir, f"{competition_manager.competition_name}_{timestamp}")
        os.makedirs(competition_folder, exist_ok=True)
        
        # Initialize competition manager
        competition_manager.competition_folder = competition_folder
        
        debug_print(f"Competition '{competition_manager.competition_name}' setup complete!")
        debug_print(f"Competition folder: {competition_folder}")
        
        return True
        
    except Exception as e:
        debug_print(f"Error in competition setup: {e}")
        return False

def start_camera():
    """Start camera capture"""
    global camera_active, cap, current_frame, current_mesh_frame
    
    try:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            debug_print("Error: Camera not accessible")
            return False
            
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        camera_active = True
        debug_print("✅ Camera started successfully")
        return True
        
    except Exception as e:
        debug_print(f"❌ Camera initialization error: {e}")
        return False

def camera_loop():
    """Main camera processing loop"""
    global current_frame, current_mesh_frame, frame_counter
    
    calibration_frames = 0
    calibration_complete = False
    
    # Initialize MediaPipe
    with mp_selfie.SelfieSegmentation(model_selection=1) as seg, \
         mp_pose.Pose(static_image_mode=False,
                      model_complexity=1,
                      min_detection_confidence=0.75,
                      min_tracking_confidence=0.75) as pose:
        
        debug_print("✅ MediaPipe initialized - Camera processing started")
        
        while camera_active and cap and cap.isOpened():
            try:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.01)
                    continue
                
                height, width = frame.shape[:2]
                frame_counter += 1
                timestamp = frame_counter * 0.033
                
                # Create mesh frame (black background)
                mesh_frame = np.zeros_like(frame)
                
                # Background processing with improved segmentation
                try:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    seg_results = seg.process(rgb_frame)
                    
                    if seg_results and seg_results.segmentation_mask is not None:
                        mask = seg_results.segmentation_mask
                        blurred = cv2.GaussianBlur(frame, (31, 31), 0)
                        mask_smooth = cv2.GaussianBlur(mask, (7, 7), 0)
                        condition = mask_smooth > 0.4
                        condition_3 = np.dstack((condition, condition, condition))
                        composed = np.where(condition_3, frame, blurred * 0.3).astype(np.uint8)
                        human_detected = np.any(condition)
                    else:
                        composed = frame.copy()
                        human_detected = False
                except Exception as e:
                    composed = frame.copy()
                    human_detected = True  # Continue anyway
                
                # Pose processing
                frame_metrics = None
                
                if human_detected:
                    try:
                        pose_results = pose.process(rgb_frame)
                        
                        if pose_results and pose_results.pose_landmarks:
                            landmarks = pose_results.pose_landmarks.landmark
                            
                            # Calibration phase
                            if not calibration_complete and calibration_frames < 90:
                                calibration_frames += 1
                                progress = int((calibration_frames / 90) * 40)
                                bar = "█" * progress + "░" * (40 - progress)
                                cv2.putText(composed, f"INITIALIZING SYSTEM... {calibration_frames}/90", 
                                           (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                                           0.8, (0, 255, 0), 2, cv2.LINE_AA)
                                cv2.putText(composed, f"[{bar}] {int((calibration_frames/90)*100)}%", 
                                           (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 
                                           0.6, (0, 255, 0), 2, cv2.LINE_AA)
                                
                                if calibration_frames >= 90:
                                    calibration_complete = True
                                    debug_print("✅ System calibration complete!")
                            
                            # Process frame data after calibration
                            if calibration_complete:
                                frame_metrics = process_frame_data(landmarks, frame_counter, timestamp)
                                
                                # Update trajectory visualization
                                update_trajectory_visualization(landmarks, width, height)
                                
                                # Rep state processing
                                if tracking_active and frame_metrics:
                                    update_rep_state(frame_metrics['avg_shoulder_angle'], timestamp, frame_metrics)
                            
                            # Draw enhanced pose landmarks
                            try:
                                # Main frame with human
                                mp_drawing.draw_landmarks(
                                    composed, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=3, circle_radius=3),
                                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=3, circle_radius=2)
                                )
                                
                                # Mesh frame - enhanced visualization
                                mp_drawing.draw_landmarks(
                                    mesh_frame, pose_results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                    mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=4, circle_radius=5),
                                    mp_drawing.DrawingSpec(color=(0, 255, 255), thickness=4, circle_radius=4)
                                )
                                
                                # Add key joint highlights
                                key_landmarks = [
                                    mp_pose.PoseLandmark.LEFT_SHOULDER,
                                    mp_pose.PoseLandmark.RIGHT_SHOULDER,
                                    mp_pose.PoseLandmark.LEFT_ELBOW,
                                    mp_pose.PoseLandmark.RIGHT_ELBOW,
                                    mp_pose.PoseLandmark.LEFT_WRIST,
                                    mp_pose.PoseLandmark.RIGHT_WRIST
                                ]
                                
                                for landmark in key_landmarks:
                                    point = landmarks[landmark.value]
                                    if point.visibility > 0.6:
                                        x, y = int(point.x * width), int(point.y * height)
                                        cv2.circle(composed, (x, y), 8, (255, 255, 0), -1)
                                        cv2.circle(composed, (x, y), 10, (0, 255, 0), 2)
                                        cv2.circle(mesh_frame, (x, y), 10, (255, 255, 0), -1)
                                        cv2.circle(mesh_frame, (x, y), 12, (0, 255, 0), 3)
                                
                            except Exception as e:
                                debug_print(f"Drawing landmarks error: {e}")
                            
                            # Draw enhanced trajectory paths
                            if calibration_complete and len(trajectory_colors) > 0:
                                draw_trajectory_path(composed, left_wrist_trajectory, trajectory_colors, thickness=3)
                                draw_trajectory_path(composed, right_wrist_trajectory, trajectory_colors, thickness=3)
                                draw_trajectory_path(mesh_frame, left_wrist_trajectory, trajectory_colors, thickness=5)
                                draw_trajectory_path(mesh_frame, right_wrist_trajectory, trajectory_colors, thickness=5)
                    
                    except Exception as e:
                        debug_print(f"Pose processing error: {e}")
                
                # Add enhanced status overlay
                current_participant = competition_manager.get_current_participant()
                if current_participant:
                    # Status background
                    cv2.rectangle(composed, (10, 10), (500, 120), (0, 0, 0), -1)
                    cv2.rectangle(composed, (10, 10), (500, 120), (0, 255, 0), 2)
                    
                    # Participant info
                    cv2.putText(composed, f"PARTICIPANT: {current_participant['name']}", 
                               (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    # Rep counter with grade
                    rep_text = f"REPS: {len(session_data.reps)}"
                    if session_data.reps:
                        latest_grade = session_data.reps[-1].form_grade
                        rep_text += f" | LAST: {latest_grade}"
                    cv2.putText(composed, rep_text, 
                               (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
                    
                    # State indicator
                    state_color = (0, 255, 0) if tracking_active else (100, 100, 100)
                    state_text = f"STATE: {rep_state.upper()}" if tracking_active else "STATE: STANDBY"
                    cv2.putText(composed, state_text, 
                               (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2, cv2.LINE_AA)
                    
                    # Live metrics
                    if tracking_active and frame_metrics:
                        cv2.putText(composed, f"ROM: {frame_metrics['avg_shoulder_angle']:.0f}°", 
                                   (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2, cv2.LINE_AA)
                
                # Add system info to mesh frame
                cv2.rectangle(mesh_frame, (10, 10), (400, 60), (0, 0, 0), -1)
                cv2.rectangle(mesh_frame, (10, 10), (400, 60), (0, 255, 0), 2)
                cv2.putText(mesh_frame, "POSE ANALYSIS VIEW", 
                           (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
                
                # Update global frames
                current_frame = composed.copy()
                current_mesh_frame = mesh_frame.copy()
                
                time.sleep(0.033)  # ~30 FPS
                
            except Exception as e:
                debug_print(f"Error in camera loop: {e}")
                time.sleep(0.1)

def generate_frames():
    """Generate frames for video streaming"""
    global current_frame
    
    while True:
        if current_frame is not None:
            try:
                ret, buffer = cv2.imencode('.jpg', current_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                debug_print(f"Error encoding frame: {e}")
        time.sleep(0.033)

def generate_mesh_frames():
    """Generate mesh frames for video streaming"""
    global current_mesh_frame
    
    while True:
        if current_mesh_frame is not None:
            try:
                ret, buffer = cv2.imencode('.jpg', current_mesh_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ret:
                    frame_bytes = buffer.tobytes()
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
            except Exception as e:
                debug_print(f"Error encoding mesh frame: {e}")
        time.sleep(0.033)

# Flask Routes
@app.route('/')
def index():
    """Main dashboard"""
    return render_template('index.html')

@app.route('/competition')
def competition():
    """Competition management page"""
    return render_template('competition.html')

@app.route('/analytics')
def analytics():
    """Analytics and visualization page"""
    participants = competition_manager.participants
    return render_template('analytics.html', participants=participants)

@app.route('/leaderboard')
def leaderboard_page():
    """Leaderboard page"""
    leaderboard = competition_manager.get_leaderboard_data()
    return render_template('leaderboard.html', leaderboard=leaderboard)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/mesh_feed')
def mesh_feed():
    return Response(generate_mesh_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    """Get current system status"""
    current_participant = competition_manager.get_current_participant()
    leaderboard = competition_manager.get_leaderboard_data()
    
    status_data = {
        'tracking_active': tracking_active,
        'rep_state': rep_state,
        'rep_count': len(session_data.reps),
        'current_participant': current_participant['name'] if current_participant else None,
        'participant_completed': current_participant['completed'] if current_participant else False,
        'leaderboard': leaderboard,
        'competition_name': competition_manager.competition_name,
        'total_participants': len(competition_manager.participants)
    }
    
    # Add current rep details if available
    if session_data.reps:
        latest_rep = session_data.reps[-1]
        status_data['latest_score'] = latest_rep.rep_total_score
        status_data['latest_grade'] = latest_rep.form_grade
        status_data['latest_warnings'] = latest_rep.warnings
    
    # Add real-time metrics if available
    if tracking_active and len(session_data.frame_data) > 0:
        latest_frame = session_data.frame_data[-1]
        status_data['current_metrics'] = {
            'left_angle': latest_frame.get('left_shoulder_angle', 0),
            'right_angle': latest_frame.get('right_shoulder_angle', 0),
            'avg_angle': latest_frame.get('avg_shoulder_angle', 0),
            'symmetry_diff': abs(latest_frame.get('left_shoulder_angle', 0) - latest_frame.get('right_shoulder_angle', 0)),
            'torso_tilt': latest_frame.get('torso_tilt', 0),
            'visibility': latest_frame.get('visibility_score', 0)
        }
    
    return jsonify(status_data)

@app.route('/api/new_participant', methods=['POST'])
def new_participant():
    """Add new participant with custom name"""
    try:
        data = request.get_json()
        name = data.get('name', '').strip()
        
        if not name:
            return jsonify({'success': False, 'error': 'Name is required'})
        
        if len(name) < 2:
            return jsonify({'success': False, 'error': 'Name must be at least 2 characters'})
        
        if len(name) > 30:
            return jsonify({'success': False, 'error': 'Name must be less than 30 characters'})
        
        # Check for duplicate names
        existing_names = [p['name'].lower() for p in competition_manager.participants]
        if name.lower() in existing_names:
            return jsonify({'success': False, 'error': 'Name already exists'})
        
        # Add participant
        participant = competition_manager.add_participant(name)
        
        # Reset session for new participant
        global session_data, rep_state, current_rep_data
        session_data = SessionData()
        rep_state = "idle"
        current_rep_data = None
        
        # Clear trajectory data
        left_wrist_trajectory.clear()
        right_wrist_trajectory.clear()
        trajectory_colors.clear()
        
        debug_print(f"New participant added: {name}")
        
        return jsonify({'success': True, 'participant': participant})
        
    except Exception as e:
        debug_print(f"Error adding new participant: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/start_tracking', methods=['POST'])
def start_tracking():
    """Start tracking for current participant"""
    global tracking_active, session_data
    
    try:
        current_participant = competition_manager.get_current_participant()
        if not current_participant or current_participant['completed']:
            return jsonify({'success': False, 'error': 'No active participant'})
        
        if tracking_active:
            return jsonify({'success': False, 'error': 'Already tracking'})
        
        tracking_active = True
        session_data = SessionData()
        session_data.user_name = current_participant['name']
        current_participant['start_time'] = datetime.datetime.now()
        
        debug_print(f"Started tracking for {current_participant['name']}")
        
        return jsonify({'success': True})
        
    except Exception as e:
        debug_print(f"Error starting tracking: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/stop_tracking', methods=['POST'])
def stop_tracking():
    """Stop tracking and complete current participant"""
    global tracking_active
    
    try:
        if not tracking_active:
            return jsonify({'success': False, 'error': 'Not currently tracking'})
        
        current_participant = competition_manager.get_current_participant()
        if not current_participant:
            return jsonify({'success': False, 'error': 'No active participant'})
        
        tracking_active = False
        
        # Complete current participant
        completed_participant = competition_manager.complete_current_participant(session_data)
        
        debug_print(f"Stopped tracking for {current_participant['name']}")
        debug_print(f"Final Score: {completed_participant['final_score']:.1f} | Grade: {completed_participant['form_grade']}")
        
        return jsonify({
            'success': True, 
            'final_score': completed_participant['final_score'],
            'form_grade': completed_participant['form_grade'],
            'rep_count': completed_participant['rep_count']
        })
        
    except Exception as e:
        debug_print(f"Error stopping tracking: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/reset_reps', methods=['POST'])
def reset_reps():
    """Reset rep counter for current participant"""
    try:
        current_participant = competition_manager.get_current_participant()
        if not current_participant:
            return jsonify({'success': False, 'error': 'No active participant'})
        
        # Reset session data
        session_data.reps = []
        session_data.rep_durations = []
        session_data.rest_periods = []
        session_data.frame_data = []
        
        # Clear trajectory data
        left_wrist_trajectory.clear()
        right_wrist_trajectory.clear()
        trajectory_colors.clear()
        
        global rep_state, current_rep_data
        rep_state = "idle"
        current_rep_data = None
        
        debug_print(f"Reset reps for {current_participant['name']}")
        
        return jsonify({'success': True})
        
    except Exception as e:
        debug_print(f"Error resetting reps: {e}")
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/participant_analysis/<participant_id>')
def get_participant_analysis(participant_id):
    """Get detailed analysis for a specific participant"""
    try:
        participant = None
        for p in competition_manager.participants:
            if p['id'] == participant_id:
                participant = p
                break
        
        if not participant or not participant['completed']:
            return jsonify({'success': False, 'error': 'Participant not found or not completed'})
        
        session = participant['session_data']
        
        # Generate analysis data
        analysis_data = {
            'participant_name': participant['name'],
            'final_score': participant['final_score'],
            'form_grade': participant['form_grade'],
            'rep_count': participant['rep_count'],
            'total_duration': (participant['end_time'] - participant['start_time']).total_seconds() if participant['end_time'] and participant['start_time'] else 0,
            'reps': []
        }
        
        # Add rep-by-rep analysis
        for rep in session.reps:
            rep_analysis = {
                'rep_number': rep.rep_number,
                'score': rep.rep_total_score,
                'grade': rep.form_grade,
                'duration': rep.rep_duration,
                'rom_total': rep.rom_total,
                'symmetry_diff': rep.symmetry_diff,
                'warnings': rep.warnings,
                'detailed_scores': {
                    'rom': rep.score_rom * 20,
                    'symmetry': rep.score_symmetry * 15,
                    'tempo': rep.score_tempo * 12,
                    'stability': rep.score_torso_stability * 15,
                    'smoothness': rep.score_smoothness * 12,
                    'elbow': rep.score_elbow_position * 8,
                    'path': rep.score_arm_path * 8,
                    'scapular': rep.score_scapular * 5,
                    'trajectory': rep.score_trajectory * 5
                }
            }
            analysis_data['reps'].append(rep_analysis)
        
        return jsonify({'success': True, 'analysis': analysis_data})
        
    except Exception as e:
        debug_print(f"Error getting participant analysis: {e}")
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    # Initialize system
    debug_print("🚀 Starting Advanced Lateral Raise Competition System...")
    
    # Setup competition
    if not setup_competition():
        debug_print("❌ Competition setup failed")
        exit(1)
    
    # Start camera
    if not start_camera():
        debug_print("❌ Camera initialization failed")
        exit(1)
    
    # Start camera processing in background thread
    camera_thread = threading.Thread(target=camera_loop)
    camera_thread.daemon = True
    camera_thread.start()
    
    debug_print("✅ System initialized successfully!")
    debug_print("🌐 Web interface: http://localhost:5005")
    debug_print("🏆 Competition ready for participants!")
    
    try:
        app.run(host='0.0.0.0', port=5005, debug=False, threaded=True)
    except KeyboardInterrupt:
        debug_print("🛑 System shutdown by user")
    finally:
        camera_active = False
        if cap:
            cap.release()
        debug_print("✅ Cleanup completed")