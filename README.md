# Sleep Disorder Classification — ML from Scratch

Implementation of 3 supervised machine learning models **from scratch** (no sklearn)
on the Sleep Health and Lifestyle dataset, as part of a university project at
Universidad Pablo de Olavide (Seville) — Erasmus program.

## Models implemented
| Model | Task | Result |
|---|---|---|
| Linear Regression | Predict Sleep Duration (continuous) | Good convergence |
| Logistic Regression | Classify sleep disorder presence (binary) | ~90% accuracy |
| Neural Network (feed-forward) | Same classification task | ~90% accuracy |

## Key techniques
- Data preprocessing: z-score normalization, one-hot encoding, train/test split (80/20)
- Gradient descent implemented manually
- Hyperparameter analysis: learning rate, initialization strategies, iterations
- Model comparison with confusion matrices and convergence curves

## Stack
Python · NumPy · Pandas · Jupyter Notebook

## How to run
Open notebooks in this order:
1. `notebooks/analisis_exploratorio.ipynb` — exploratory data analysis
2. `notebooks/regresion_lineal.ipynb` — linear regression
3. `notebooks/regresion_logistica.ipynb` — logistic regression
4. `notebooks/red_neuronal.ipynb` — neural network

## Report
See [`Report.pdf`](./Report.pdf) for full analysis, results and visualizations.

## Authors
- Matteo Onofri — [GitHub](https://github.com/Matte1404)
- Bryan Alejandro Amaya Pérez — [LinkedIn](https://www.linkedin.com/in/bryan-amaya/)
