"""
Example usage of the Binaural Audio Path Optimization System
"""

import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from simulation_engine import SimulationEngine, AudioSource
from genetic_optimizer import GeneticAlgorithmOptimizer
from visualization import RealTimeVisualizer, OptimizationMonitor

def example_basic_optimization():
    """
    Example of basic path optimization between two audio sources.
    """
    print("Running basic optimization example...")
    
    # Initialize simulation
    sim_engine = SimulationEngine()
    
    # Configure audio sources
    source1 = AudioSource(position=(2, 2, 1.5), frequency=440, amplitude=1.0, name="Piano")
    source2 = AudioSource(position=(8, 8, 1.5), frequency=880, amplitude=1.0, name="Violin")
    
    sim_engine.environment.sources = [source1, source2]
    sim_engine.path_evaluator = sim_engine.path_evaluator.__class__(
        sim_engine.environment, sim_engine.binaural_processor
    )
    
    # Setup path optimization
    start_pos = np.array([1, 1, 1.5])
    end_pos = np.array([9, 9, 1.5])
    target_source = 0  # Optimize for first source (Piano)
    
    # Initialize genetic algorithm
    optimizer = GeneticAlgorithmOptimizer(
        population_size=30,
        mutation_rate=0.15,
        crossover_rate=0.8,
        max_generations=50
    )
    
    # Setup monitoring
    monitor = OptimizationMonitor("optimization_log.csv")
    
    # Define fitness function
    def fitness_function(chromosome):
        path_points = chromosome.get_path_points()
        head_orientations = chromosome.get_head_orientations()
        return sim_engine.path_evaluator.evaluate_path(
            path_points, target_source, head_orientations
        )
    
    # Callbacks for monitoring
    def generation_callback(stats, population):
        monitor.log_generation(stats)
    
    optimizer.set_callbacks(generation_callback)
    monitor.start_monitoring()
    
    # Run optimization
    print("Starting optimization...")
    results = optimizer.optimize(
        fitness_function=fitness_function,
        start_pos=start_pos,
        end_pos=end_pos,
        num_waypoints=6,
        bounds=sim_engine.environment.bounds
    )
    
    # Display results
    print(f"\\nOptimization Results:")
    print(f"Best fitness: {results['best_fitness']:.3f}")
    print(f"Generations: {results['generations']}")
    
    if results['best_chromosome']:
        best_path = results['best_chromosome'].get_path_points()
        evaluation = results['best_chromosome'].evaluation_data
        
        print(f"\\nBest Path Evaluation:")
        print(f"Mean audio quality: {evaluation['mean_audio_quality']:.2f} dB")
        print(f"Mean BMLD: {evaluation['mean_bmld']:.2f} dB")
        print(f"Total distance: {evaluation['total_distance']:.2f} m")
        
        # Plot results
        plot_optimization_results(results, sim_engine)
    
    return results

def plot_optimization_results(results, sim_engine):
    """Plot the optimization results."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot fitness evolution
    ax = axes[0, 0]
    generations = [stats['generation'] for stats in results['fitness_history']]
    best_fitnesses = [stats['best_fitness'] for stats in results['fitness_history']]
    mean_fitnesses = [stats['mean_fitness'] for stats in results['fitness_history']]
    
    ax.plot(generations, best_fitnesses, 'r-', label='Best', linewidth=2)
    ax.plot(generations, mean_fitnesses, 'b-', label='Mean', alpha=0.7)
    ax.set_xlabel('Generation')
    ax.set_ylabel('Fitness')
    ax.set_title('Fitness Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot best path (top view)
    ax = axes[0, 1]
    if results['best_chromosome']:
        path = results['best_chromosome'].get_path_points()
        x_coords = [p[0] for p in path]
        y_coords = [p[1] for p in path]
        
        ax.plot(x_coords, y_coords, 'g-', linewidth=3, label='Optimal Path')
        ax.scatter([x_coords[0]], [y_coords[0]], c='green', s=100, marker='o', label='Start')
        ax.scatter([x_coords[-1]], [y_coords[-1]], c='red', s=100, marker='s', label='End')
        
        # Plot audio sources
        for i, source in enumerate(sim_engine.environment.sources):
            pos = source.position
            ax.scatter([pos[0]], [pos[1]], c=f'C{i}', s=150, marker='*', 
                      label=f'{source.name} ({source.frequency}Hz)')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_title('Optimal Path (Top View)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect('equal')
    
    # Plot audio quality along path
    ax = axes[1, 0]
    if results['best_chromosome'] and 'audio_quality_scores' in results['best_chromosome'].evaluation_data:
        scores = results['best_chromosome'].evaluation_data['audio_quality_scores']
        positions = range(len(scores))
        
        ax.plot(positions, scores, 'b-', linewidth=2)
        ax.set_xlabel('Path Position')
        ax.set_ylabel('SNR (dB)')
        ax.set_title('Audio Quality Along Path')
        ax.grid(True, alpha=0.3)
    
    # Plot BMLD along path
    ax = axes[1, 1]
    if results['best_chromosome'] and 'bmld_scores' in results['best_chromosome'].evaluation_data:
        scores = results['best_chromosome'].evaluation_data['bmld_scores']
        positions = range(len(scores))
        
        ax.plot(positions, scores, 'r-', linewidth=2)
        ax.set_xlabel('Path Position')
        ax.set_ylabel('BMLD (dB)')
        ax.set_title('Binaural Masking Level Difference')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('optimization_results.png', dpi=300, bbox_inches='tight')
    print("Results plot saved as 'optimization_results.png'")
    plt.show()

def example_parameter_study():
    """
    Example of studying the effect of different parameters.
    """
    print("Running parameter study example...")
    
    # Test different source configurations
    configurations = [
        {"freq1": 440, "freq2": 880, "desc": "Octave apart"},
        {"freq1": 440, "freq2": 500, "desc": "Close frequencies"},
        {"freq1": 200, "freq2": 2000, "desc": "Wide separation"},
    ]
    
    results = {}
    
    for config in configurations:
        print(f"\\nTesting: {config['desc']}")
        
        # Setup simulation
        sim_engine = SimulationEngine()
        source1 = AudioSource((2, 2, 1.5), config["freq1"], 1.0, "Source 1")
        source2 = AudioSource((8, 8, 1.5), config["freq2"], 1.0, "Source 2")
        
        sim_engine.environment.sources = [source1, source2]
        sim_engine.path_evaluator = sim_engine.path_evaluator.__class__(
            sim_engine.environment, sim_engine.binaural_processor
        )
        
        # Quick optimization
        optimizer = GeneticAlgorithmOptimizer(
            population_size=20, max_generations=25
        )
        
        def fitness_function(chromosome):
            path_points = chromosome.get_path_points()
            head_orientations = chromosome.get_head_orientations()
            return sim_engine.path_evaluator.evaluate_path(
                path_points, 0, head_orientations
            )
        
        result = optimizer.optimize(
            fitness_function, 
            np.array([1, 1, 1.5]), 
            np.array([9, 9, 1.5]), 
            num_waypoints=4
        )
        
        results[config['desc']] = result['best_fitness']
        print(f"Best fitness: {result['best_fitness']:.3f}")
    
    # Compare results
    print("\\nParameter Study Results:")
    for desc, fitness in results.items():
        print(f"{desc}: {fitness:.3f}")

def example_binaural_analysis():
    """
    Example of analyzing binaural cues at different positions.
    """
    print("Running binaural analysis example...")
    
    # Setup environment
    sim_engine = SimulationEngine()
    
    # Create a grid of listener positions
    x_positions = np.linspace(1, 9, 9)
    y_positions = np.linspace(1, 9, 9)
    
    bmld_map = np.zeros((len(y_positions), len(x_positions)))
    
    # Calculate BMLD at each position
    for i, y in enumerate(y_positions):
        for j, x in enumerate(x_positions):
            listener_pos = np.array([x, y, 1.5])
            head_orientation = 0.0  # Facing forward
            
            source1 = sim_engine.environment.sources[0]
            source2 = sim_engine.environment.sources[1]
            
            bmld = sim_engine.binaural_processor.calculate_bmld(
                source1, source2, listener_pos, head_orientation
            )
            bmld_map[i, j] = bmld
    
    # Plot BMLD heatmap
    plt.figure(figsize=(10, 8))
    plt.imshow(bmld_map, extent=[1, 9, 1, 9], origin='lower', cmap='viridis')
    plt.colorbar(label='BMLD (dB)')
    plt.xlabel('X Position (m)')
    plt.ylabel('Y Position (m)')
    plt.title('Binaural Masking Level Difference Map')
    
    # Mark source positions
    for i, source in enumerate(sim_engine.environment.sources):
        pos = source.position
        plt.scatter(pos[0], pos[1], c='red', s=100, marker='*', 
                   label=f'{source.name}')
    
    plt.legend()
    plt.tight_layout()
    plt.savefig('bmld_heatmap.png', dpi=300, bbox_inches='tight')
    print("BMLD heatmap saved as 'bmld_heatmap.png'")
    plt.show()

if __name__ == "__main__":
    print("Binaural Audio Path Optimization Examples")
    print("=" * 50)
    
    try:
        # Run basic optimization
        results = example_basic_optimization()
        
        print("\\n" + "=" * 50)
        
        # Run parameter study
        example_parameter_study()
        
        print("\\n" + "=" * 50)
        
        # Run binaural analysis
        example_binaural_analysis()
        
        print("\\nAll examples completed successfully!")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
