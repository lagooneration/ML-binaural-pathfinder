"""
Simple test script to verify the binaural audio simulation system works.
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from simulation_engine import SimulationEngine, AudioSource
        print("✓ SimulationEngine imported successfully")
        
        from genetic_optimizer import GeneticAlgorithmOptimizer
        print("✓ GeneticAlgorithmOptimizer imported successfully")
        
        from visualization import RealTimeVisualizer, OptimizationMonitor
        print("✓ Visualization modules imported successfully")
        
        return True
    except ImportError as e:
        print(f"✗ Import error: {e}")
        return False

def test_basic_functionality():
    """Test basic functionality of the system."""
    print("\nTesting basic functionality...")
    
    try:
        # Import modules
        from simulation_engine import SimulationEngine, AudioSource
        from genetic_optimizer import GeneticAlgorithmOptimizer
        import numpy as np
        
        # Test SimulationEngine
        sim = SimulationEngine()
        print("✓ SimulationEngine created")
        
        # Test AudioSource
        source = AudioSource(position=(2, 2, 1.5), frequency=440, amplitude=1.0, name="Test")
        print("✓ AudioSource created")
        
        # Test binaural processing
        listener_pos = np.array([5, 5, 1.5])
        intensity = source.get_intensity_at_position(listener_pos)
        print(f"✓ Audio intensity calculated: {intensity:.4f}")
        
        # Test ITD calculation
        itd = sim.binaural_processor.calculate_itd(
            source.position, listener_pos, 0.0
        )
        print(f"✓ ITD calculated: {itd*1000:.2f} ms")
        
        # Test genetic algorithm initialization
        optimizer = GeneticAlgorithmOptimizer(population_size=10, max_generations=5)
        print("✓ GeneticAlgorithmOptimizer created")
        
        return True
        
    except Exception as e:
        print(f"✗ Functionality test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_simple_optimization():
    """Test a simple optimization run."""
    print("\nTesting simple optimization...")
    
    try:
        from simulation_engine import SimulationEngine, AudioSource
        from genetic_optimizer import GeneticAlgorithmOptimizer
        import numpy as np
        
        # Setup simulation
        sim = SimulationEngine()
        
        # Define a simple fitness function
        def simple_fitness(chromosome):
            path = chromosome.get_path_points()
            head_orientations = chromosome.get_head_orientations()
            return sim.path_evaluator.evaluate_path(path, 0, head_orientations)
        
        # Run a very small optimization
        optimizer = GeneticAlgorithmOptimizer(
            population_size=5, 
            max_generations=3,
            mutation_rate=0.2
        )
        
        start_pos = np.array([1, 1, 1.5])
        end_pos = np.array([9, 9, 1.5])
        
        print("Running mini optimization...")
        results = optimizer.optimize(
            fitness_function=simple_fitness,
            start_pos=start_pos,
            end_pos=end_pos,
            num_waypoints=3,
            bounds=sim.environment.bounds
        )
        
        print(f"✓ Optimization completed!")
        print(f"  Best fitness: {results['best_fitness']:.3f}")
        print(f"  Generations: {results['generations']}")
        
        return True
        
    except Exception as e:
        print(f"✗ Optimization test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("Binaural Audio Path Optimization - System Test")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_basic_functionality,
        test_simple_optimization
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            print()
        except Exception as e:
            print(f"✗ Test failed with exception: {e}")
            print()
    
    print("=" * 50)
    print(f"Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        print("\nNext steps:")
        print("1. Run 'python main.py' for the full GUI interface")
        print("2. Run 'python examples.py' for demonstration examples")
    else:
        print("❌ Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    main()
