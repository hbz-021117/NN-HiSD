# NN-HiSD

NN-HiSD, a method which utilizes a neural network surrogate model to approximate the energy function and employs HiSD on this surrogate model to compute saddle points.

## File Directory Structure

```
├── core/                  # Core algorithm implementation
│   ├── hisd.py            # HiSD algorithm core implementation
│   ├── hisdnn.py          # Neural network-based HiSD
│   ├── trainer.py         # Neural network trainer
│   └── __init__.py
├── examples/              # Example folders
│   ├── ex1_simple/        # Simple potential model examples
│   │   └── ...            configurations
│   ├── ex2_mb/            # Muller-Brown potential examples
│   │   └── ...
│   ├── ex3_rosenbrock/    # Rosenbrock potential examples
│   │   └── ...
│   ├── ex4_nanma/         # Alanine dipeptide model examples
│   │   └── ...
│   └── ex5_bacterial/     # Bacterial model examples   
│       └── ...
├── utils/                 # Utility functions
│   ├── createdata.py      # Dataset creation tools
│   ├── hessian_utils.py   # Hessian matrix calculation tools
│   ├── networks.py        # Neural network structure 
|   └── __init__.py
├── train.py               # Main neural network training script
├── environment.yml        # Environment dependencies
└── README.md              # Project documentation
```

### Directory Structure Description

- **core/**: Contains the core implementation of the algorithm, including the basic HiSD algorithm implementation, neural network-based extension, and neural network trainer.

- **examples/**: Contains 5 different examples, ranging from simple potential models to complex molecular systems:
  - **ex1_simple/**: Simple 2D and 3D potential models for demonstrating the basic working principles of the algorithm.
  - **ex2_mb/**: Muller-Brown potential model examples comparing the effects with and without gradient information.
  - **ex3_rosenbrock/**: Rosenbrock potential model examples studying the impact of different point numbers on results.
  - **ex4_nanma/**: Alanine dipeptide molecular model demonstrating the algorithm's application in biomolecular systems.
  - **ex5_bacterial/**: Bacterial model examples building surrogate models based on experimental data.

- **utils/**: Provides various utility functions, including data generation, Hessian matrix calculation, and neural network structure definitions.

- **train.py**: The main neural network training script used to train surrogate models in different examples.

## Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/NN-HiSD.git
    cd NN-HiSD
    ```

2.  **Create and activate the Conda environment:**
    The `environment.yml` file contains all the necessary dependencies.
    
    ```bash
    conda env create -f environment.yml
    conda activate nnhisd
    ```

## Reproducing the Experiments

**Important:** All commands below should be run from the root directory of the project (`NN-HiSD/`).

## Experiment

##### All of the following commands must be run in the directory 'nnhisd', not in any of its subdirectories.

## Example 1: Simple 2D/3D Model

This example demonstrates the core functionality on simple 2D and 3D potentials.

1. **Train the Surrogate Model:**
   ```bash
   python train.py examples/ex1_simple/simple2d.json
   ```

2. **Analyze Surrogate Quality:**
   Calculate and plot order-1 and order-2 derivative differences over training epochs.
   ```bash
   python examples/ex1_simple/epsilons.py
   python examples/ex1_simple/epsilons_calculate.py
   ```

3. **Run HiSD and Compare Trajectories:**
   Visualize optimization paths on both exact and surrogate models.
   ```bash
   python examples/ex1_simple/traj.py
   ```

4. **Additional Analyses:**
   - Compare dimer method vs. AD for Hessian calculation: `python examples/ex1_simple/diff.py`
   - Test robustness with Gaussian noise in training data: `python examples/ex1_simple/addnoise.py`
   - Run on 3D potential: `python examples/ex1_simple/simple3d.py`
   - Construct and plot solution landscape for 3D model (α=3, α=7):
     ```bash
     python exactSL.py
     python surrogateSL.py
     python tree1.py
     python tree2.py
     ```

---

## Example 2: Muller-Brown Potential

This example analyzes neural network surrogate models for Muller-Brown potential systems.

1. **Train the Surrogate Model:**
   ```bash
   python train.py examples/ex2_mb/mb.json
   ```

2. **Compare Trajectories:**
   Visualize optimization paths between exact and surrogate models.
   ```bash
   python examples/ex2_mb/traj.py
   ```

3. **Gradient Impact Analysis:**
   Compare saddle point errors with and without gradient information.
   ```bash
   python examples/ex2_mb/mb_grads.py      # With gradients
   python examples/ex2_mb/mb_nograds.py    # Without gradients
   ```

4. **Additional Analyses:**
   - Compare HiSD parameters: `python examples/ex2_mb/mbdiff.py`
   - Modified Muller-Brown potential:
     ```bash
     python train.py examples/ex2_mb/mmb.json
     python examples/ex2_mb/mmbdiff.py
     ```

---

## Example 3: Rosenbrock Function

This example demonstrates surrogate model performance with varying training data sizes on the Rosenbrock function.

1. **Train with Different Point Numbers:**
   ```bash
   python train.py examples/ex3_rosenbrock/rosenbrock.json
   ```

2. **Calculate Saddle Points:**
   Analyze performance with different numbers of training points.
   ```bash
   python examples/ex3_rosenbrock/saddle.py
   ```

3. **Additional Analyses:**
   - Compare HiSD parameters: `python examples/ex3_rosenbrock/diff.py`
   - Gaussian Process Regression comparison (10k points): `python examples/ex3_rosenbrock/GPR.py`

---

## Example 4: Alanine Dipeptide

This example applies the method to molecular dynamics simulations using NAMD.

**Prerequisites:** Install NAMD package and copy `output/vacuum.conf` to `examples/ex4_nanma/`

1. **Generate Training Data and Train Model:**
   
   ```bash
   python examples/ex4_nanma/training.py
   ```
   
2. **Construct Solution Landscape:**
   ```bash
   python examples/ex4_nanma/saddle.py
   ```

3. **Visualization:**
   Plot energy and solution landscapes.
   ```bash
   python examples/ex4_nanma/energy.py     # Energy landscape
   python examples/ex4_nanma/tree.py       # Solution landscape
   ```

4. **Additional Analysis:**
   - Gaussian Process Regression comparison: `python examples/ex4_nanma/gpr.py`

---

## Example 5: Bacterial Ribosomal Assembly Intermediates

This example analyzes experimental bacterial system data using surrogate models.

**Data Files:** `examples/ex5_bacterial/num.txt`, `examples/ex5_bacterial/tsne_s28.npy`

1. **Visualize Experimental Data:**
   Plot piecewise-linear interpolation of experimental data.
   ```bash
   python examples/ex5_bacterial/energy1.py
   ```

2. **Train Surrogate Model:**
   ```bash
   python examples/ex5_bacterial/training.py
   ```

3. **Construct Solution Landscape:**
   ```bash
   python examples/ex5_bacterial/saddle.py
   ```

4. **Visualization:**
   Plot energy and solution landscapes of the surrogate model.
   
   ```bash
   python examples/ex5_bacterial/energy2.py     # Energy landscape
   python examples/ex5_bacterial/tree.py        # Solution landscape
   ```

## Citing this work

Yuankai Liu, Lei Zhang, Jin Zhao, "Neural Network-based High-index Saddle Dynamics Method for Searching Saddle Points and Solution Landscape".
arXiv preprint arXiv:2411.16200 (2024).

```
@article{Liu2024NNHiSD,
  title={Neural Network-based High-index Saddle Dynamics Method for Searching Saddle Points and Solution Landscape},
  author={Yuankai Liu, Lei Zhang, Jin Zhao},
  journal={arXiv preprint arXiv:2411.16200},
  year={2024}}
```

