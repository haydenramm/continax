# Turn and Face the Strange Codebase
This is the codebase for the paper "Turn and Face the Strange" by Ramm et al. (2026). 

This codebase includes from-scratch implementations of several popular continual learning techniques.
- EWC
- VOGN
- GEM
- VCL

These have been implemented in PyTorch 2.14.1. Previous implementations are deprecated for various reasons (see the associated repositories for details).

## Setup
In order to setup the environment and check whether cuda is available, run the setup script. 
```bash
bash setup_environment.sh
```

## Running Experiments
There are several experiments which we have implemented in order to demonstrate our thesis about the random variables of the BNNs in a continual learning context.