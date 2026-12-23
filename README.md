# ISLA: Infrastructure Spectral Latent Atlas

Code of the paper "Infrastructure Spectral Latent Atlas for Queryable Reconstruction and Exploration of Structure Populations" (under review).

- `ISLA all experiments.py` runs all experiments. The numbered scripts run one experiment each (Sections 4.1 to 4.4).
- `window_index_and_roles.csv` lists every candidate window with its start and end time and its role in the train/test split.
- `requirements.txt` lists the software versions (Python 3.10).

Random seeds are 42 (main results), 43 and 44.

The scripts expect the records `B1.csv` to `B6.csv` in a folder `data`, each with a time column and 18 acceleration channels, and the ambient and walking recordings in `data/retest`. The acceleration records cannot be shared publicly and are not included.
