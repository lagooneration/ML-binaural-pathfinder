"""
Binaural Audio Path Optimization Simulation
==========================================

This simulation creates a 3D environment with two audio sources and uses machine learning
to find optimal paths that consider binaural masking level differences (BMLD).

Features:
- 3D spatial audio simulation
- Binaural masking calculations
- Genetic algorithm for path optimization
- Real-time visualization of evolution cycles
- Interactive UI for parameter adjustment
"""

import sys
import os

# Add the src directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from simulation_engine import SimulationEngine
from ui.main_interface import MainInterface

def main():
    """Main entry point for the simulation."""
    print("Starting Binaural Audio Path Optimization Simulation...")
    print("Initializing UI interface...")
    
    try:
        # Initialize the main interface
        app = MainInterface()
        app.run()
    except KeyboardInterrupt:
        print("\nSimulation interrupted by user.")
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
