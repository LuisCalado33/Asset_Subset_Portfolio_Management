"""
Data pipeline of the paper: download of the panels from Refinitiv/LSEG Eikon and their
cleaning (see data_pipeline/README.md). Run its modules from the root of the repository:

    python -m data_pipeline.download --universe pit
    python -m data_pipeline.download_fx
    python -m data_pipeline.clean --universe pit
    python -m data_pipeline.synthetic --out data/synthetic     # synthetic panels, no license needed
"""
