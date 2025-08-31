"""
Real-time Visualization System for Path Optimization
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.patches as patches
from mpl_toolkits.mplot3d import Axes3D
from typing import List, Dict, Optional, Tuple
import threading
import queue
import time

class RealTimeVisualizer:
    """Real-time visualization of the genetic algorithm optimization process."""
    
    def __init__(self, environment_bounds: Tuple[float, float, float] = (10, 10, 3)):
        self.bounds = environment_bounds
        self.fig = None
        self.axes = {}
        self.update_queue = queue.Queue()
        self.is_running = False
        
        # Data storage for real-time updates
        self.current_generation = 0
        self.fitness_history = []
        self.current_population = []
        self.best_path = None
        self.sources = []
        
        # Animation objects
        self.path_lines = {}
        self.population_plots = {}
        self.fitness_plots = {}
        
    def setup_plots(self):
        """Initialize the plot layout."""
        self.fig = plt.figure(figsize=(16, 12))
        
        # 3D environment view
        self.axes['3d'] = self.fig.add_subplot(2, 3, (1, 4), projection='3d')
        self.axes['3d'].set_title('3D Environment & Best Path')
        self.axes['3d'].set_xlim(0, self.bounds[0])
        self.axes['3d'].set_ylim(0, self.bounds[1])
        self.axes['3d'].set_zlim(0, self.bounds[2])
        self.axes['3d'].set_xlabel('X (m)')
        self.axes['3d'].set_ylabel('Y (m)')
        self.axes['3d'].set_zlabel('Z (m)')
        
        # Top-down view
        self.axes['2d'] = self.fig.add_subplot(2, 3, 2)
        self.axes['2d'].set_title('Top-Down View (XY Plane)')
        self.axes['2d'].set_xlim(0, self.bounds[0])
        self.axes['2d'].set_ylim(0, self.bounds[1])
        self.axes['2d'].set_xlabel('X (m)')
        self.axes['2d'].set_ylabel('Y (m)')
        self.axes['2d'].grid(True, alpha=0.3)
        self.axes['2d'].set_aspect('equal')
        
        # Population fitness distribution
        self.axes['fitness_dist'] = self.fig.add_subplot(2, 3, 3)
        self.axes['fitness_dist'].set_title('Population Fitness Distribution')
        self.axes['fitness_dist'].set_xlabel('Fitness')
        self.axes['fitness_dist'].set_ylabel('Count')
        
        # Fitness evolution over generations
        self.axes['fitness_evolution'] = self.fig.add_subplot(2, 3, 5)
        self.axes['fitness_evolution'].set_title('Fitness Evolution')
        self.axes['fitness_evolution'].set_xlabel('Generation')
        self.axes['fitness_evolution'].set_ylabel('Fitness')
        self.axes['fitness_evolution'].grid(True, alpha=0.3)
        
        # Audio quality along best path
        self.axes['audio_quality'] = self.fig.add_subplot(2, 3, 6)
        self.axes['audio_quality'].set_title('Audio Quality Along Path')
        self.axes['audio_quality'].set_xlabel('Path Position')
        self.axes['audio_quality'].set_ylabel('SNR (dB)')
        self.axes['audio_quality'].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
    def update_sources(self, sources: List[Dict]):
        """Update audio source information."""
        self.sources = sources
        self._redraw_sources()
    
    def _redraw_sources(self):
        """Redraw audio sources on plots."""
        if not self.sources:
            return
            
        # Clear previous source plots
        for ax_name in ['3d', '2d']:
            ax = self.axes[ax_name]
            # Remove existing source plots
            for artist in ax.collections[:]:
                if hasattr(artist, '_source_marker'):
                    artist.remove()
        
        # Plot sources
        for i, source in enumerate(self.sources):
            pos = source['position']
            color = f'C{i}'
            size = 100
            
            # 3D plot
            self.axes['3d'].scatter([pos[0]], [pos[1]], [pos[2]], 
                                  c=color, s=size, marker='*', 
                                  label=f"{source['name']} ({source['frequency']}Hz)")
            
            # 2D plot
            circle = plt.Circle((pos[0], pos[1]), 0.3, color=color, alpha=0.7)
            self.axes['2d'].add_patch(circle)
            self.axes['2d'].text(pos[0], pos[1] + 0.5, source['name'], 
                               ha='center', va='bottom', fontsize=8)
        
        # Add legends
        self.axes['3d'].legend()
    
    def update_generation(self, generation_stats: Dict, population: List):
        """Update visualization with new generation data."""
        self.current_generation = generation_stats['generation']
        self.fitness_history.append(generation_stats)
        self.current_population = population
        
        # Queue update for thread-safe matplotlib updates
        self.update_queue.put(('generation', generation_stats, population))
    
    def update_best_path(self, best_chromosome):
        """Update visualization with new best path."""
        self.best_path = best_chromosome
        self.update_queue.put(('best_path', best_chromosome))
    
    def _process_updates(self):
        """Process queued updates."""
        try:
            while not self.update_queue.empty():
                update_type, *data = self.update_queue.get_nowait()
                
                if update_type == 'generation':
                    generation_stats, population = data
                    self._update_generation_plots(generation_stats, population)
                elif update_type == 'best_path':
                    best_chromosome = data[0]
                    self._update_path_plots(best_chromosome)
                    
        except queue.Empty:
            pass
    
    def _update_generation_plots(self, generation_stats: Dict, population: List):
        """Update generation-related plots."""
        # Update fitness evolution
        ax = self.axes['fitness_evolution']
        ax.clear()
        ax.set_title('Fitness Evolution')
        ax.set_xlabel('Generation')
        ax.set_ylabel('Fitness')
        ax.grid(True, alpha=0.3)
        
        if self.fitness_history:
            generations = [stats['generation'] for stats in self.fitness_history]
            best_fitnesses = [stats['best_fitness'] for stats in self.fitness_history]
            mean_fitnesses = [stats['mean_fitness'] for stats in self.fitness_history]
            
            ax.plot(generations, best_fitnesses, 'r-', label='Best', linewidth=2)
            ax.plot(generations, mean_fitnesses, 'b-', label='Mean', alpha=0.7)
            ax.legend()
        
        # Update fitness distribution
        ax = self.axes['fitness_dist']
        ax.clear()
        ax.set_title(f'Population Fitness Distribution (Gen {self.current_generation})')
        ax.set_xlabel('Fitness')
        ax.set_ylabel('Count')
        
        if population:
            fitnesses = [chromosome.fitness for chromosome in population]
            ax.hist(fitnesses, bins=20, alpha=0.7, color='skyblue')
            ax.axvline(generation_stats['best_fitness'], color='red', 
                      linestyle='--', label=f"Best: {generation_stats['best_fitness']:.2f}")
            ax.axvline(generation_stats['mean_fitness'], color='blue', 
                      linestyle='--', label=f"Mean: {generation_stats['mean_fitness']:.2f}")
            ax.legend()
    
    def _update_path_plots(self, best_chromosome):
        """Update path visualization plots."""
        if not best_chromosome:
            return
            
        path_points = best_chromosome.get_path_points()
        head_orientations = best_chromosome.get_head_orientations()
        
        # Clear previous path plots
        for ax_name in ['3d', '2d']:
            ax = self.axes[ax_name]
            # Remove existing path plots
            for line in ax.lines[:]:
                if hasattr(line, '_path_marker'):
                    line.remove()
        
        # Extract coordinates
        x_coords = [p[0] for p in path_points]
        y_coords = [p[1] for p in path_points]
        z_coords = [p[2] for p in path_points]
        
        # 3D path
        line_3d, = self.axes['3d'].plot(x_coords, y_coords, z_coords, 
                                       'g-', linewidth=3, alpha=0.8, label='Best Path')
        line_3d._path_marker = True
        
        # Mark start and end
        self.axes['3d'].scatter([x_coords[0]], [y_coords[0]], [z_coords[0]], 
                              c='green', s=100, marker='o', label='Start')
        self.axes['3d'].scatter([x_coords[-1]], [y_coords[-1]], [z_coords[-1]], 
                              c='red', s=100, marker='s', label='End')
        
        # 2D path
        line_2d, = self.axes['2d'].plot(x_coords, y_coords, 'g-', linewidth=3, alpha=0.8)
        line_2d._path_marker = True
        
        # Mark start and end in 2D
        self.axes['2d'].scatter([x_coords[0]], [y_coords[0]], c='green', s=100, marker='o')
        self.axes['2d'].scatter([x_coords[-1]], [y_coords[-1]], c='red', s=100, marker='s')
        
        # Show head orientations as arrows in 2D
        for i in range(0, len(path_points), 2):  # Show every other orientation
            x, y = x_coords[i], y_coords[i]
            angle = head_orientations[i]
            dx = 0.3 * np.cos(angle)
            dy = 0.3 * np.sin(angle)
            self.axes['2d'].arrow(x, y, dx, dy, head_width=0.1, 
                                head_length=0.1, fc='orange', ec='orange', alpha=0.7)
        
        # Update audio quality plot
        if hasattr(best_chromosome, 'evaluation_data') and 'audio_quality_scores' in best_chromosome.evaluation_data:
            ax = self.axes['audio_quality']
            ax.clear()
            ax.set_title('Audio Quality Along Best Path')
            ax.set_xlabel('Path Position')
            ax.set_ylabel('SNR (dB)')
            ax.grid(True, alpha=0.3)
            
            audio_scores = best_chromosome.evaluation_data['audio_quality_scores']
            bmld_scores = best_chromosome.evaluation_data['bmld_scores']
            
            positions = range(len(audio_scores))
            ax.plot(positions, audio_scores, 'b-', label='SNR', linewidth=2)
            ax2 = ax.twinx()
            ax2.plot(positions, bmld_scores, 'r--', label='BMLD', alpha=0.7)
            ax2.set_ylabel('BMLD (dB)', color='red')
            
            ax.legend(loc='upper left')
            ax2.legend(loc='upper right')
    
    def start_animation(self, interval: int = 100):
        """Start the real-time animation."""
        if self.fig is None:
            self.setup_plots()
            
        self.is_running = True
        
        def animate(frame):
            if self.is_running:
                self._process_updates()
            return []
        
        self.animation = FuncAnimation(self.fig, animate, interval=interval, blit=False)
        return self.animation
    
    def stop_animation(self):
        """Stop the animation."""
        self.is_running = False
        if hasattr(self, 'animation'):
            self.animation.event_source.stop()
    
    def show(self):
        """Show the plot."""
        if self.fig:
            plt.show()
    
    def save_final_results(self, filename: str = "optimization_results.png"):
        """Save the final visualization results."""
        if self.fig:
            self.fig.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Results saved to {filename}")

class OptimizationMonitor:
    """Monitors and logs optimization progress."""
    
    def __init__(self, log_file: Optional[str] = None):
        self.log_file = log_file
        self.start_time = None
        self.generation_times = []
        
    def start_monitoring(self):
        """Start monitoring the optimization."""
        self.start_time = time.time()
        self.generation_times = []
        
        if self.log_file:
            with open(self.log_file, 'w') as f:
                f.write("Generation,Best_Fitness,Mean_Fitness,Std_Fitness,Time_Elapsed\\n")
    
    def log_generation(self, generation_stats: Dict):
        """Log generation statistics."""
        current_time = time.time()
        elapsed = current_time - self.start_time if self.start_time else 0
        self.generation_times.append(elapsed)
        
        print(f"Generation {generation_stats['generation']:3d}: "
              f"Best={generation_stats['best_fitness']:7.3f}, "
              f"Mean={generation_stats['mean_fitness']:7.3f}, "
              f"Std={generation_stats['std_fitness']:6.3f}, "
              f"Time={elapsed:6.1f}s")
        
        if self.log_file:
            with open(self.log_file, 'a') as f:
                f.write(f"{generation_stats['generation']},"
                       f"{generation_stats['best_fitness']},"
                       f"{generation_stats['mean_fitness']},"
                       f"{generation_stats['std_fitness']},"
                       f"{elapsed}\\n")
    
    def get_statistics(self) -> Dict:
        """Get optimization statistics."""
        total_time = self.generation_times[-1] if self.generation_times else 0
        avg_generation_time = np.mean(np.diff(self.generation_times)) if len(self.generation_times) > 1 else 0
        
        return {
            'total_time': total_time,
            'average_generation_time': avg_generation_time,
            'total_generations': len(self.generation_times)
        }
