# Third-party code

The JVHW estimator uses the code of its authors. Clone it into this folder:

    git clone https://github.com/EEthinker/JVHW_Entropy_Estimators

The folder `third_party/JVHW_Entropy_Estimators/Python/` must contain `est_entro.py` and `poly_coeff_entro.mat`.
The scripts in `additional/` also use the code of two further estimators:

    git clone https://github.com/dmitrip/PML
    git clone https://github.com/Albuso0/entropy WY

The PYM estimator in `code/core.py` is a Python port of the MATLAB code of its authors (https://github.com/pillowlab/PYMentropy). It approximates
the curvature of the posterior at its mode by finite differences and provides an input of the model. All reported PYM
results use `additional/pym_accurate.py`, which computes the curvature analytically, as the code of the authors does.
