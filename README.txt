Sparse DTI project (ECS 271)

Selected evaluation results
Open results/full-20261204T044555Z-srdjldvt/accuracy_vs_ndirs.png for the comparison
across direction counts. The example_slice image shows the six-direction
FA estimates and absolute errors for sub-1003. The summary CSVs contain
accuracy, uncertainty calibration and stress-test metrics. The accompanying
run tables and p2_coverage.csv identify the methods and cases evaluated.
The held-out subjects are sub-1003 and sub-1004. The direction counts
are 6, 9 and 12. The tables and figures come from the same saved run.

Source notebooks in execution order
1. dti_data_pipeline.ipynb prepares the data. Set RUN_BATCH=True for the cohort.
2. dti_p2_workstation_gpu.ipynb trains the models and exports predictions.
3. p3_evaluation_connected.ipynb evaluates the baselines and trained models.

For a new workstation run, set DTI_PROJECT to the absolute path of the
extracted project directory before starting Jupyter. P1 uses AWS CLI,
DIPY, nibabel, NumPy and Matplotlib. P2 needs a CUDA-enabled PyTorch build
(the project GPU environment used torch 2.11.0+cu128). P3 also uses SciPy
and pandas. The saved CSVs and PNGs can be opened directly.
