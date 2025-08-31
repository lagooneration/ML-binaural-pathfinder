"""
Simulation Engine for Binaural Audio Path Optimization
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import euclidean
from typing import List, Tuple, Dict, Optional
import math

class AudioSource:
    """Represents an audio source in 3D space."""
    
    def __init__(self, position: Tuple[float, float, float], 
                 frequency: float, amplitude: float, name: str = "Source"):
        self.position = np.array(position)
        self.frequency = frequency
        self.amplitude = amplitude
        self.name = name
    
    def get_intensity_at_position(self, listener_pos: np.ndarray) -> float:
        """Calculate sound intensity at listener position using inverse square law."""
        distance = np.linalg.norm(listener_pos - self.position)
        if distance < 0.1:  # Prevent division by zero
            distance = 0.1
        return self.amplitude / (distance ** 2)
    
    def get_phase_at_position(self, listener_pos: np.ndarray, time: float = 0) -> float:
        """Calculate phase at listener position."""
        distance = np.linalg.norm(listener_pos - self.position)
        # Speed of sound: 343 m/s
        phase_delay = (distance / 343.0) * self.frequency * 2 * np.pi
        return (2 * np.pi * self.frequency * time - phase_delay) % (2 * np.pi)

class BinauralProcessor:
    """Handles binaural audio processing and masking calculations."""
    
    def __init__(self, head_size: float = 0.175):  # Average head size ~17.5cm
        self.head_size = head_size
        self.ear_separation = head_size
    
    def calculate_ear_positions(self, listener_pos: np.ndarray, 
                               head_orientation: float) -> Tuple[np.ndarray, np.ndarray]:
        """Calculate left and right ear positions based on head orientation."""
        # Head orientation in radians (0 = facing positive X)
        left_ear_offset = np.array([-self.ear_separation/2 * np.sin(head_orientation),
                                   self.ear_separation/2 * np.cos(head_orientation), 0])
        right_ear_offset = np.array([self.ear_separation/2 * np.sin(head_orientation),
                                    -self.ear_separation/2 * np.cos(head_orientation), 0])
        
        left_ear = listener_pos + left_ear_offset
        right_ear = listener_pos + right_ear_offset
        
        return left_ear, right_ear
    
    def calculate_itd(self, source_pos: np.ndarray, listener_pos: np.ndarray, 
                      head_orientation: float) -> float:
        """Calculate Interaural Time Difference (ITD)."""
        left_ear, right_ear = self.calculate_ear_positions(listener_pos, head_orientation)
        
        dist_left = np.linalg.norm(source_pos - left_ear)
        dist_right = np.linalg.norm(source_pos - right_ear)
        
        # Speed of sound: 343 m/s
        itd = (dist_left - dist_right) / 343.0
        return itd
    
    def calculate_ild(self, source_pos: np.ndarray, listener_pos: np.ndarray, 
                      head_orientation: float) -> float:
        """Calculate Interaural Level Difference (ILD)."""
        left_ear, right_ear = self.calculate_ear_positions(listener_pos, head_orientation)
        
        # Simple head shadow model
        angle_left = self._calculate_head_shadow_angle(source_pos, listener_pos, left_ear)
        angle_right = self._calculate_head_shadow_angle(source_pos, listener_pos, right_ear)
        
        # Head shadow attenuation (simplified model)
        attenuation_left = self._head_shadow_attenuation(angle_left)
        attenuation_right = self._head_shadow_attenuation(angle_right)
        
        ild = 20 * np.log10(attenuation_right / attenuation_left) if attenuation_left > 0 else 0
        return ild
    
    def _calculate_head_shadow_angle(self, source_pos: np.ndarray, 
                                    listener_pos: np.ndarray, ear_pos: np.ndarray) -> float:
        """Calculate angle for head shadow effect."""
        source_vec = source_pos - listener_pos
        ear_vec = ear_pos - listener_pos
        
        if np.linalg.norm(source_vec) == 0 or np.linalg.norm(ear_vec) == 0:
            return 0
        
        cos_angle = np.dot(source_vec, ear_vec) / (np.linalg.norm(source_vec) * np.linalg.norm(ear_vec))
        cos_angle = np.clip(cos_angle, -1, 1)
        return np.arccos(cos_angle)
    
    def _head_shadow_attenuation(self, angle: float) -> float:
        """Calculate head shadow attenuation based on angle."""
        # Simplified model: maximum attenuation at 90 degrees
        max_attenuation_db = 20  # dB
        normalized_angle = abs(angle) / (np.pi / 2)
        attenuation_db = max_attenuation_db * np.sin(normalized_angle)
        return 10 ** (-attenuation_db / 20)
    
    def calculate_bmld(self, source1: AudioSource, source2: AudioSource,
                       listener_pos: np.ndarray, head_orientation: float) -> float:
        """
        Calculate Binaural Masking Level Difference (BMLD).
        
        BMLD represents how much better we can detect a signal in noise
        when using both ears compared to one ear.
        """
        left_ear, right_ear = self.calculate_ear_positions(listener_pos, head_orientation)
        
        # Calculate phase differences for both sources at both ears
        phase1_left = source1.get_phase_at_position(left_ear)
        phase1_right = source1.get_phase_at_position(right_ear)
        phase2_left = source2.get_phase_at_position(left_ear)
        phase2_right = source2.get_phase_at_position(right_ear)
        
        # Interaural phase differences
        ipd1 = phase1_left - phase1_right
        ipd2 = phase2_left - phase2_right
        
        # BMLD depends on the phase relationship between signal and masker
        phase_diff = abs(ipd1 - ipd2)
        phase_diff = min(phase_diff, 2 * np.pi - phase_diff)  # Take smaller angle
        
        # BMLD typically ranges from 0 to 15 dB
        bmld = 15 * np.sin(phase_diff / 2) ** 2
        
        return bmld

class Environment3D:
    """Represents the 3D environment for the simulation."""
    
    def __init__(self, bounds: Tuple[float, float, float] = (10.0, 10.0, 3.0)):
        self.bounds = bounds  # (width, length, height)
        self.sources: List[AudioSource] = []
        self.obstacles: List[Dict] = []  # For future obstacle implementation
        
    def add_source(self, source: AudioSource):
        """Add an audio source to the environment."""
        self.sources.append(source)
    
    def is_valid_position(self, position: np.ndarray) -> bool:
        """Check if a position is within bounds."""
        return (0 <= position[0] <= self.bounds[0] and
                0 <= position[1] <= self.bounds[1] and
                0 <= position[2] <= self.bounds[2])

class PathEvaluator:
    """Evaluates path quality based on binaural masking effects."""
    
    def __init__(self, environment: Environment3D, binaural_processor: BinauralProcessor):
        self.environment = environment
        self.binaural_processor = binaural_processor
    
    def evaluate_path(self, path: List[np.ndarray], target_source_idx: int = 0,
                     head_orientations: Optional[List[float]] = None) -> Dict[str, float]:
        """
        Evaluate a path based on audio quality metrics.
        
        Args:
            path: List of 3D positions along the path
            target_source_idx: Index of the target source to optimize for
            head_orientations: Head orientation at each path point
        
        Returns:
            Dictionary with evaluation metrics
        """
        if len(self.environment.sources) < 2:
            raise ValueError("Need at least 2 audio sources for evaluation")
        
        if head_orientations is None:
            head_orientations = [0.0] * len(path)
        
        total_distance = self._calculate_path_distance(path)
        audio_quality_scores = []
        bmld_scores = []
        
        target_source = self.environment.sources[target_source_idx]
        interfering_sources = [s for i, s in enumerate(self.environment.sources) 
                             if i != target_source_idx]
        
        for i, (pos, orientation) in enumerate(zip(path, head_orientations)):
            # Calculate signal-to-noise ratio
            target_intensity = target_source.get_intensity_at_position(pos)
            
            total_interference = 0
            total_bmld = 0
            
            for interfering_source in interfering_sources:
                interference_intensity = interfering_source.get_intensity_at_position(pos)
                bmld = self.binaural_processor.calculate_bmld(
                    target_source, interfering_source, pos, orientation
                )
                
                # BMLD improves signal detection
                effective_interference = interference_intensity * (10 ** (-bmld / 20))
                total_interference += effective_interference
                total_bmld += bmld
            
            # Signal-to-noise ratio in dB
            if total_interference > 0:
                snr = 20 * np.log10(target_intensity / total_interference)
            else:
                snr = 100  # Very high SNR
            
            audio_quality_scores.append(snr)
            bmld_scores.append(total_bmld / len(interfering_sources))
        
        # Calculate overall metrics
        mean_audio_quality = np.mean(audio_quality_scores)
        min_audio_quality = np.min(audio_quality_scores)
        mean_bmld = np.mean(bmld_scores)
        
        # Fitness function (to be maximized)
        # Balance between audio quality and path efficiency
        distance_penalty = total_distance * 0.1
        fitness = mean_audio_quality + mean_bmld - distance_penalty
        
        return {
            'fitness': fitness,
            'mean_audio_quality': mean_audio_quality,
            'min_audio_quality': min_audio_quality,
            'mean_bmld': mean_bmld,
            'total_distance': total_distance,
            'audio_quality_scores': audio_quality_scores,
            'bmld_scores': bmld_scores
        }
    
    def _calculate_path_distance(self, path: List[np.ndarray]) -> float:
        """Calculate total distance of a path."""
        total_distance = 0
        for i in range(1, len(path)):
            total_distance += np.linalg.norm(path[i] - path[i-1])
        return total_distance

class SimulationEngine:
    """Main simulation engine coordinating all components."""
    
    def __init__(self):
        self.environment = Environment3D()
        self.binaural_processor = BinauralProcessor()
        self.path_evaluator = None
        self.reset_simulation()
    
    def reset_simulation(self):
        """Reset the simulation to initial state."""
        self.environment = Environment3D()
        self.binaural_processor = BinauralProcessor()
        
        # Add default sources
        source1 = AudioSource((2, 2, 1.5), frequency=440, amplitude=1.0, name="Source 1")
        source2 = AudioSource((8, 8, 1.5), frequency=880, amplitude=1.0, name="Source 2")
        
        self.environment.add_source(source1)
        self.environment.add_source(source2)
        
        self.path_evaluator = PathEvaluator(self.environment, self.binaural_processor)
    
    def set_sources(self, source_configs: List[Dict]):
        """Set audio sources from configuration."""
        self.environment.sources.clear()
        for config in source_configs:
            source = AudioSource(
                position=config['position'],
                frequency=config['frequency'],
                amplitude=config['amplitude'],
                name=config.get('name', f"Source {len(self.environment.sources) + 1}")
            )
            self.environment.add_source(source)
        
        self.path_evaluator = PathEvaluator(self.environment, self.binaural_processor)
    
    def get_environment_state(self) -> Dict:
        """Get current environment state for visualization."""
        return {
            'bounds': self.environment.bounds,
            'sources': [
                {
                    'name': source.name,
                    'position': source.position.tolist(),
                    'frequency': source.frequency,
                    'amplitude': source.amplitude
                }
                for source in self.environment.sources
            ]
        }
