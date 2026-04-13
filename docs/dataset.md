# Dataset Notes — UrbanSound8K

**Citation:** Salamon, J., et al. "A dataset for urban sound research." ACM MM 2014.  
Official page: https://urbansounddataset.weebly.com/urbansound8k.html

**License:** CC BY-NC 4.0 (non-commercial). Use per dataset terms.

## Structure (after unzip)
data/UrbanSound8K/
├─ audio/
│  ├─ fold1/ ... fold10/
└─ metadata/
   └─ UrbanSound8K.csv

## This project
- Uses the provided 10-fold protocol.
- Saves a fixed class list to `configs/classes.json` (from EDA).
- Keeps all processing local/offline for the MVP demo.
