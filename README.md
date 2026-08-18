# Protein Folding Prediction

To run the AI model for protein folding prediction, execute:

```bash
python script_execution.py
```

## Dataset Configuration

Before running the script, choose the number of proteins to download from the **Protein Data Bank (PDB)** and use as input for the model.

This parameter can be configured in the `create_pdb_splits.py` function, which handles downloading the proteins and splitting them into the datasets required by the model.

After setting the desired number of proteins, run `script_execution.py` to start the entire pipeline.
