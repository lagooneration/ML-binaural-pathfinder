"""
Main User Interface for Binaural Audio Path Optimization
"""

import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import numpy as np
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import json
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from simulation_engine import SimulationEngine, AudioSource
from genetic_optimizer import GeneticAlgorithmOptimizer
from visualization import RealTimeVisualizer, OptimizationMonitor

class AudioSourceEditor:
    """Widget for editing audio source parameters."""
    
    def __init__(self, parent, source_idx: int, on_change_callback=None):
        self.parent = parent
        self.source_idx = source_idx
        self.on_change_callback = on_change_callback
        
        # Default values
        self.position = [2.0, 2.0, 1.5]
        self.frequency = 440.0
        self.amplitude = 1.0
        self.name = f"Source {source_idx + 1}"
        
        self.setup_widgets()
    
    def setup_widgets(self):
        """Setup the UI widgets for source editing."""
        # Main frame
        self.frame = ttk.LabelFrame(self.parent, text=f"Audio Source {self.source_idx + 1}")
        
        # Name
        ttk.Label(self.frame, text="Name:").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        self.name_var = tk.StringVar(value=self.name)
        self.name_entry = ttk.Entry(self.frame, textvariable=self.name_var, width=15)
        self.name_entry.grid(row=0, column=1, columnspan=2, sticky="ew", padx=5, pady=2)
        self.name_var.trace('w', self._on_change)
        
        # Position
        ttk.Label(self.frame, text="Position (X, Y, Z):").grid(row=1, column=0, sticky="w", padx=5, pady=2)
        
        self.pos_vars = []
        for i, coord in enumerate(['X', 'Y', 'Z']):
            var = tk.DoubleVar(value=self.position[i])
            var.trace('w', self._on_change)
            self.pos_vars.append(var)
            
            ttk.Label(self.frame, text=f"{coord}:").grid(row=2+i, column=0, sticky="w", padx=15, pady=1)
            spinbox = ttk.Spinbox(self.frame, from_=0, to=10, increment=0.1, 
                                textvariable=var, width=8, format="%.1f")
            spinbox.grid(row=2+i, column=1, sticky="ew", padx=5, pady=1)
            ttk.Label(self.frame, text="m").grid(row=2+i, column=2, sticky="w", padx=2, pady=1)
        
        # Frequency
        ttk.Label(self.frame, text="Frequency:").grid(row=5, column=0, sticky="w", padx=5, pady=2)
        self.freq_var = tk.DoubleVar(value=self.frequency)
        self.freq_var.trace('w', self._on_change)
        freq_spinbox = ttk.Spinbox(self.frame, from_=20, to=20000, increment=10, 
                                  textvariable=self.freq_var, width=8, format="%.0f")
        freq_spinbox.grid(row=5, column=1, sticky="ew", padx=5, pady=2)
        ttk.Label(self.frame, text="Hz").grid(row=5, column=2, sticky="w", padx=2, pady=2)
        
        # Amplitude
        ttk.Label(self.frame, text="Amplitude:").grid(row=6, column=0, sticky="w", padx=5, pady=2)
        self.amp_var = tk.DoubleVar(value=self.amplitude)
        self.amp_var.trace('w', self._on_change)
        amp_spinbox = ttk.Spinbox(self.frame, from_=0.1, to=10.0, increment=0.1, 
                                 textvariable=self.amp_var, width=8, format="%.1f")
        amp_spinbox.grid(row=6, column=1, sticky="ew", padx=5, pady=2)
        
        # Configure column weights
        self.frame.columnconfigure(1, weight=1)
    
    def _on_change(self, *args):
        """Called when any parameter changes."""
        self.update_values()
        if self.on_change_callback:
            self.on_change_callback()
    
    def update_values(self):
        """Update internal values from widgets."""
        self.name = self.name_var.get()
        self.position = [var.get() for var in self.pos_vars]
        self.frequency = self.freq_var.get()
        self.amplitude = self.amp_var.get()
    
    def get_config(self) -> Dict:
        """Get source configuration."""
        self.update_values()
        return {
            'name': self.name,
            'position': self.position,
            'frequency': self.frequency,
            'amplitude': self.amplitude
        }
    
    def set_config(self, config: Dict):
        """Set source configuration."""
        self.name_var.set(config.get('name', self.name))
        for i, var in enumerate(self.pos_vars):
            var.set(config.get('position', self.position)[i])
        self.freq_var.set(config.get('frequency', self.frequency))
        self.amp_var.set(config.get('amplitude', self.amplitude))
        self.update_values()

class PathConfigWidget:
    """Widget for configuring path parameters."""
    
    def __init__(self, parent, on_change_callback=None):
        self.parent = parent
        self.on_change_callback = on_change_callback
        
        # Default values
        self.start_pos = [1.0, 1.0, 1.5]
        self.end_pos = [9.0, 9.0, 1.5]
        self.target_source = 0
        
        self.setup_widgets()
    
    def setup_widgets(self):
        """Setup the UI widgets for path configuration."""
        self.frame = ttk.LabelFrame(self.parent, text="Path Configuration")
        
        # Start position
        ttk.Label(self.frame, text="Start Position (X, Y, Z):").grid(row=0, column=0, columnspan=3, sticky="w", padx=5, pady=2)
        self.start_vars = []
        for i, coord in enumerate(['X', 'Y', 'Z']):
            var = tk.DoubleVar(value=self.start_pos[i])
            var.trace('w', self._on_change)
            self.start_vars.append(var)
            
            ttk.Label(self.frame, text=f"{coord}:").grid(row=1, column=i, sticky="w", padx=5, pady=1)
            spinbox = ttk.Spinbox(self.frame, from_=0, to=10, increment=0.1, 
                                textvariable=var, width=6, format="%.1f")
            spinbox.grid(row=2, column=i, sticky="ew", padx=5, pady=1)
        
        # End position
        ttk.Label(self.frame, text="End Position (X, Y, Z):").grid(row=3, column=0, columnspan=3, sticky="w", padx=5, pady=2)
        self.end_vars = []
        for i, coord in enumerate(['X', 'Y', 'Z']):
            var = tk.DoubleVar(value=self.end_pos[i])
            var.trace('w', self._on_change)
            self.end_vars.append(var)
            
            ttk.Label(self.frame, text=f"{coord}:").grid(row=4, column=i, sticky="w", padx=5, pady=1)
            spinbox = ttk.Spinbox(self.frame, from_=0, to=10, increment=0.1, 
                                textvariable=var, width=6, format="%.1f")
            spinbox.grid(row=5, column=i, sticky="ew", padx=5, pady=1)
        
        # Target source
        ttk.Label(self.frame, text="Target Source:").grid(row=6, column=0, sticky="w", padx=5, pady=2)
        self.target_var = tk.IntVar(value=self.target_source)
        self.target_var.trace('w', self._on_change)
        self.target_combo = ttk.Combobox(self.frame, textvariable=self.target_var, 
                                       values=[0, 1], state="readonly", width=10)
        self.target_combo.grid(row=6, column=1, sticky="ew", padx=5, pady=2)
        
        # Configure column weights
        for i in range(3):
            self.frame.columnconfigure(i, weight=1)
    
    def _on_change(self, *args):
        """Called when any parameter changes."""
        self.update_values()
        if self.on_change_callback:
            self.on_change_callback()
    
    def update_values(self):
        """Update internal values from widgets."""
        self.start_pos = [var.get() for var in self.start_vars]
        self.end_pos = [var.get() for var in self.end_vars]
        self.target_source = self.target_var.get()
    
    def get_config(self) -> Dict:
        """Get path configuration."""
        self.update_values()
        return {
            'start_pos': self.start_pos,
            'end_pos': self.end_pos,
            'target_source': self.target_source
        }

class OptimizationControlWidget:
    """Widget for controlling optimization parameters."""
    
    def __init__(self, parent):
        self.parent = parent
        
        # Default values
        self.population_size = 50
        self.max_generations = 100
        self.mutation_rate = 0.1
        self.crossover_rate = 0.8
        self.num_waypoints = 8
        
        self.setup_widgets()
    
    def setup_widgets(self):
        """Setup the UI widgets for optimization control."""
        self.frame = ttk.LabelFrame(self.parent, text="Optimization Parameters")
        
        # Population size
        ttk.Label(self.frame, text="Population Size:").grid(row=0, column=0, sticky="w", padx=5, pady=2)
        self.pop_var = tk.IntVar(value=self.population_size)
        ttk.Spinbox(self.frame, from_=10, to=200, increment=10, 
                   textvariable=self.pop_var, width=8).grid(row=0, column=1, sticky="ew", padx=5, pady=2)
        
        # Max generations
        ttk.Label(self.frame, text="Max Generations:").grid(row=1, column=0, sticky="w", padx=5, pady=2)
        self.gen_var = tk.IntVar(value=self.max_generations)
        ttk.Spinbox(self.frame, from_=10, to=1000, increment=10, 
                   textvariable=self.gen_var, width=8).grid(row=1, column=1, sticky="ew", padx=5, pady=2)
        
        # Mutation rate
        ttk.Label(self.frame, text="Mutation Rate:").grid(row=2, column=0, sticky="w", padx=5, pady=2)
        self.mut_var = tk.DoubleVar(value=self.mutation_rate)
        ttk.Spinbox(self.frame, from_=0.01, to=0.5, increment=0.01, 
                   textvariable=self.mut_var, width=8, format="%.2f").grid(row=2, column=1, sticky="ew", padx=5, pady=2)
        
        # Crossover rate
        ttk.Label(self.frame, text="Crossover Rate:").grid(row=3, column=0, sticky="w", padx=5, pady=2)
        self.cross_var = tk.DoubleVar(value=self.crossover_rate)
        ttk.Spinbox(self.frame, from_=0.1, to=1.0, increment=0.1, 
                   textvariable=self.cross_var, width=8, format="%.1f").grid(row=3, column=1, sticky="ew", padx=5, pady=2)
        
        # Number of waypoints
        ttk.Label(self.frame, text="Waypoints:").grid(row=4, column=0, sticky="w", padx=5, pady=2)
        self.waypoints_var = tk.IntVar(value=self.num_waypoints)
        ttk.Spinbox(self.frame, from_=3, to=20, increment=1, 
                   textvariable=self.waypoints_var, width=8).grid(row=4, column=1, sticky="ew", padx=5, pady=2)
        
        # Configure column weight
        self.frame.columnconfigure(1, weight=1)
    
    def get_config(self) -> Dict:
        """Get optimization configuration."""
        return {
            'population_size': self.pop_var.get(),
            'max_generations': self.gen_var.get(),
            'mutation_rate': self.mut_var.get(),
            'crossover_rate': self.cross_var.get(),
            'num_waypoints': self.waypoints_var.get()
        }

class MainInterface:
    """Main user interface for the binaural audio path optimization."""
    
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Binaural Audio Path Optimization Simulator")
        self.root.geometry("1400x900")
        
        # Core components
        self.simulation_engine = SimulationEngine()
        self.optimizer = None
        self.visualizer = None
        self.monitor = None
        
        # State
        self.optimization_running = False
        self.optimization_thread = None
        
        self.setup_ui()
        self.update_simulation()
    
    def setup_ui(self):
        """Setup the main user interface."""
        # Create main paned window
        main_paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        main_paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel for controls
        left_frame = ttk.Frame(main_paned)
        main_paned.add(left_frame, weight=1)
        
        # Right panel for visualization
        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=3)
        
        self.setup_control_panel(left_frame)
        self.setup_visualization_panel(right_frame)
    
    def setup_control_panel(self, parent):
        """Setup the control panel."""
        # Notebook for different sections
        notebook = ttk.Notebook(parent)
        notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Audio Sources tab
        sources_frame = ttk.Frame(notebook)
        notebook.add(sources_frame, text="Audio Sources")
        
        # Create scrollable frame for sources
        canvas = tk.Canvas(sources_frame)
        scrollbar = ttk.Scrollbar(sources_frame, orient="vertical", command=canvas.yview)
        scrollable_frame = ttk.Frame(canvas)
        
        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        # Audio source editors
        self.source_editors = []
        for i in range(2):  # Start with 2 sources
            editor = AudioSourceEditor(scrollable_frame, i, self.on_source_change)
            editor.frame.pack(fill="x", padx=5, pady=5)
            self.source_editors.append(editor)
        
        # Path Configuration tab
        path_frame = ttk.Frame(notebook)
        notebook.add(path_frame, text="Path Config")
        
        self.path_config = PathConfigWidget(path_frame, self.on_path_change)
        self.path_config.frame.pack(fill="x", padx=5, pady=5)
        
        # Optimization tab
        opt_frame = ttk.Frame(notebook)
        notebook.add(opt_frame, text="Optimization")
        
        self.opt_config = OptimizationControlWidget(opt_frame)
        self.opt_config.frame.pack(fill="x", padx=5, pady=5)
        
        # Control buttons
        button_frame = ttk.Frame(opt_frame)
        button_frame.pack(fill="x", padx=5, pady=10)
        
        self.start_button = ttk.Button(button_frame, text="Start Optimization", 
                                     command=self.start_optimization)
        self.start_button.pack(side="left", padx=5)
        
        self.stop_button = ttk.Button(button_frame, text="Stop", 
                                    command=self.stop_optimization, state="disabled")
        self.stop_button.pack(side="left", padx=5)
        
        ttk.Button(button_frame, text="Reset", 
                  command=self.reset_simulation).pack(side="left", padx=5)
        
        # Progress bar
        self.progress_var = tk.StringVar(value="Ready")
        ttk.Label(opt_frame, textvariable=self.progress_var).pack(pady=5)
        
        self.progress_bar = ttk.Progressbar(opt_frame, mode='indeterminate')
        self.progress_bar.pack(fill="x", padx=5, pady=5)
        
        # File operations
        file_frame = ttk.LabelFrame(opt_frame, text="File Operations")
        file_frame.pack(fill="x", padx=5, pady=5)
        
        ttk.Button(file_frame, text="Save Config", 
                  command=self.save_config).pack(side="left", padx=5, pady=5)
        ttk.Button(file_frame, text="Load Config", 
                  command=self.load_config).pack(side="left", padx=5, pady=5)
        ttk.Button(file_frame, text="Export Results", 
                  command=self.export_results).pack(side="left", padx=5, pady=5)
    
    def setup_visualization_panel(self, parent):
        """Setup the visualization panel."""
        # Initialize visualizer
        self.visualizer = RealTimeVisualizer()
        self.visualizer.setup_plots()
        
        # Embed matplotlib figure in tkinter
        self.canvas = FigureCanvasTkAgg(self.visualizer.fig, parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Start animation
        self.visualizer.start_animation(interval=200)
    
    def on_source_change(self):
        """Called when audio source parameters change."""
        self.update_simulation()
    
    def on_path_change(self):
        """Called when path parameters change."""
        # Update visualization if needed
        pass
    
    def update_simulation(self):
        """Update the simulation with current parameters."""
        # Get source configurations
        source_configs = [editor.get_config() for editor in self.source_editors]
        
        # Update simulation engine
        self.simulation_engine.set_sources(source_configs)
        
        # Update visualizer
        if self.visualizer:
            self.visualizer.update_sources(source_configs)
    
    def start_optimization(self):
        """Start the optimization process."""
        if self.optimization_running:
            return
        
        self.optimization_running = True
        self.start_button.config(state="disabled")
        self.stop_button.config(state="normal")
        self.progress_bar.start()
        self.progress_var.set("Optimizing...")
        
        # Start optimization in separate thread
        self.optimization_thread = threading.Thread(target=self._run_optimization)
        self.optimization_thread.start()
    
    def _run_optimization(self):
        """Run the optimization process (in separate thread)."""
        try:
            # Get configurations
            path_config = self.path_config.get_config()
            opt_config = self.opt_config.get_config()
            
            # Initialize optimizer
            self.optimizer = GeneticAlgorithmOptimizer(
                population_size=opt_config['population_size'],
                mutation_rate=opt_config['mutation_rate'],
                crossover_rate=opt_config['crossover_rate'],
                max_generations=opt_config['max_generations']
            )
            
            # Set up monitoring
            self.monitor = OptimizationMonitor()
            
            # Set up callbacks for real-time updates
            def generation_callback(stats, population):
                if self.visualizer:
                    self.visualizer.update_generation(stats, population)
                if self.monitor:
                    self.monitor.log_generation(stats)
            
            def best_path_callback(chromosome):
                if self.visualizer:
                    self.visualizer.update_best_path(chromosome)
            
            self.optimizer.set_callbacks(generation_callback, best_path_callback)
            
            # Define fitness function
            def fitness_function(chromosome):
                path_points = chromosome.get_path_points()
                head_orientations = chromosome.get_head_orientations()
                return self.simulation_engine.path_evaluator.evaluate_path(
                    path_points, path_config['target_source'], head_orientations
                )
            
            # Start monitoring
            self.monitor.start_monitoring()
            
            # Run optimization
            start_pos = np.array(path_config['start_pos'])
            end_pos = np.array(path_config['end_pos'])
            
            results = self.optimizer.optimize(
                fitness_function=fitness_function,
                start_pos=start_pos,
                end_pos=end_pos,
                num_waypoints=opt_config['num_waypoints'],
                bounds=self.simulation_engine.environment.bounds
            )
            
            # Update UI when done
            self.root.after(0, self._optimization_complete, results)
            
        except Exception as e:
            self.root.after(0, self._optimization_error, str(e))
    
    def _optimization_complete(self, results):
        """Called when optimization completes."""
        self.optimization_running = False
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        
        if results['best_chromosome']:
            fitness = results['best_fitness']
            generations = results['generations']
            self.progress_var.set(f"Completed! Best fitness: {fitness:.3f} (Gen {generations})")
        else:
            self.progress_var.set("Optimization failed")
        
        messagebox.showinfo("Optimization Complete", 
                          f"Optimization finished!\\n"
                          f"Best fitness: {results['best_fitness']:.3f}\\n"
                          f"Generations: {results['generations']}")
    
    def _optimization_error(self, error_msg):
        """Called when optimization encounters an error."""
        self.optimization_running = False
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        self.progress_var.set("Error occurred")
        
        messagebox.showerror("Optimization Error", f"An error occurred:\\n{error_msg}")
    
    def stop_optimization(self):
        """Stop the optimization process."""
        self.optimization_running = False
        if self.optimization_thread and self.optimization_thread.is_alive():
            # Note: This is a simple stop - in a production system, 
            # you'd want a more sophisticated interruption mechanism
            pass
        
        self.start_button.config(state="normal")
        self.stop_button.config(state="disabled")
        self.progress_bar.stop()
        self.progress_var.set("Stopped")
    
    def reset_simulation(self):
        """Reset the simulation to default state."""
        self.simulation_engine.reset_simulation()
        
        # Reset source editors to default values
        default_sources = [
            {'name': 'Source 1', 'position': [2, 2, 1.5], 'frequency': 440, 'amplitude': 1.0},
            {'name': 'Source 2', 'position': [8, 8, 1.5], 'frequency': 880, 'amplitude': 1.0}
        ]
        
        for i, (editor, config) in enumerate(zip(self.source_editors, default_sources)):
            editor.set_config(config)
        
        self.update_simulation()
        self.progress_var.set("Reset complete")
    
    def save_config(self):
        """Save current configuration to file."""
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            config = {
                'sources': [editor.get_config() for editor in self.source_editors],
                'path': self.path_config.get_config(),
                'optimization': self.opt_config.get_config()
            }
            
            try:
                with open(filename, 'w') as f:
                    json.dump(config, f, indent=2)
                messagebox.showinfo("Save Successful", f"Configuration saved to {filename}")
            except Exception as e:
                messagebox.showerror("Save Error", f"Failed to save configuration:\\n{e}")
    
    def load_config(self):
        """Load configuration from file."""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    config = json.load(f)
                
                # Load source configurations
                if 'sources' in config:
                    for i, source_config in enumerate(config['sources'][:len(self.source_editors)]):
                        self.source_editors[i].set_config(source_config)
                
                # Load path configuration
                if 'path' in config:
                    path_config = config['path']
                    for i, var in enumerate(self.path_config.start_vars):
                        var.set(path_config.get('start_pos', [1, 1, 1.5])[i])
                    for i, var in enumerate(self.path_config.end_vars):
                        var.set(path_config.get('end_pos', [9, 9, 1.5])[i])
                    self.path_config.target_var.set(path_config.get('target_source', 0))
                
                # Load optimization configuration
                if 'optimization' in config:
                    opt_config = config['optimization']
                    self.opt_config.pop_var.set(opt_config.get('population_size', 50))
                    self.opt_config.gen_var.set(opt_config.get('max_generations', 100))
                    self.opt_config.mut_var.set(opt_config.get('mutation_rate', 0.1))
                    self.opt_config.cross_var.set(opt_config.get('crossover_rate', 0.8))
                    self.opt_config.waypoints_var.set(opt_config.get('num_waypoints', 8))
                
                self.update_simulation()
                messagebox.showinfo("Load Successful", f"Configuration loaded from {filename}")
                
            except Exception as e:
                messagebox.showerror("Load Error", f"Failed to load configuration:\\n{e}")
    
    def export_results(self):
        """Export optimization results."""
        if not self.visualizer:
            messagebox.showwarning("No Results", "No optimization results to export.")
            return
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                self.visualizer.save_final_results(filename)
                messagebox.showinfo("Export Successful", f"Results exported to {filename}")
            except Exception as e:
                messagebox.showerror("Export Error", f"Failed to export results:\\n{e}")
    
    def run(self):
        """Run the main application."""
        try:
            self.root.mainloop()
        finally:
            if self.visualizer:
                self.visualizer.stop_animation()
            if self.optimization_running:
                self.optimization_running = False
