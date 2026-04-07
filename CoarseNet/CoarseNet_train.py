"""Code for CoarseNet training in paper "Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge" at ICB 2018
  https://arxiv.org/pdf/1712.09401.pdf

  If you use whole or partial function in this code, please cite paper:

  @inproceedings{Nguyen_MinutiaeNet,
    author    = {Dinh-Luan Nguyen and Kai Cao and Anil K. Jain},
    title     = {Robust Minutiae Extractor: Integrating Deep Networks and Fingerprint Domain Knowledge},
    booktitle = {The 11th International Conference on Biometrics, 2018},
    year      = {2018},
    }
"""

import os, sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from datetime import datetime
import argparse
import torch

from MinutiaeNet_utils import *
from CoarseNet_utils import *
from CoarseNet_model import *

parser = argparse.ArgumentParser(description='CoarseNet training')
parser.add_argument('--lr',  type=float, default=0.005, help='Learning rate')
parser.add_argument('--gpu', type=str,   default='0',   help='GPU index (use "cpu" for CPU)')
args = parser.parse_args()

if args.gpu == 'cpu':
    device = torch.device('cpu')
else:
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

batch_size  = 2
input_size  = 400

train_set    = ['../Dataset/CoarseNet_train/']
validate_set = ['../path/to/your/data/']

pretrain_dir = '../Models/CoarseNet.h5'
output_dir   = '../output_CoarseNet/' + datetime.now().strftime('%Y%m%d-%H%M%S')

if __name__ == '__main__':
    output_dir = '../output_CoarseNet/trainResults/' + datetime.now().strftime('%Y%m%d-%H%M%S')
    logging = init_log(output_dir)
    logging.info("Learning rate = %s", args.lr)
    logging.info("Pretrain dir = %s", pretrain_dir)
    logging.info("Device = %s", device)

    train(input_shape=(input_size, input_size),
          train_set=train_set,
          output_dir=output_dir,
          pretrain_dir=pretrain_dir,
          batch_size=batch_size,
          test_set=validate_set,
          lr=args.lr,
          device=device,
          logging=logging)
