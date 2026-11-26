# Learned 3D keypoint baselines

The data folder already contains the per-point scores of every baseline on the
evaluation objects (`object_scores/`) and crops (`scene_scores/`), so the
tables can be reproduced without this folder. This folder reproduces the score
files: each method runs in its own environment, on the upstream code at the
commit below with the patches in `patches/`, through the adapters in `adapters/`.

| Method | Upstream | Commit | Weights |
|---|---|---|---|
| USIP | https://github.com/lijx10/USIP | `68d9b0b52de18d8caf58dd2bd49da03784747b49` | trained on our data |
| D3Feat | https://github.com/XuyangBai/D3Feat.pytorch | `44508b04281d3a728e2da68b2d637249675d1931` | trained on our data |
| SC3K | https://github.com/IIT-PAVIS/SC3K | `ab4c5d1f981e1c436c2865efaf4086975fc9fdbd` | trained on our data |
| Key-Grid | https://github.com/JackHck/Key-Grid | `744e4ef124a6bd65dba4b28ad26be55c1ceaae4b` | trained on our data |
| UKPGAN | https://github.com/qq456cvb/UKPGAN (TensorFlow, `master`) | `a36d8e5b3aea140d927983dfab45a4ffae524c71` | released universal weights |

Every adapter writes `<out_dir>/<group>/<name>.npy`, one score per point of
`pc.npy`. Methods that output a fixed set of keypoints (USIP, SC3K, Key-Grid)
give each keypoint's score to its nearest point and `-inf` to the others.

## Setup

```bash
cd baselines && mkdir -p external
git clone https://github.com/lijx10/USIP.git external/usip                 && git -C external/usip checkout 68d9b0b
git clone https://github.com/XuyangBai/D3Feat.pytorch.git external/d3feat  && git -C external/d3feat checkout 44508b0
git clone https://github.com/IIT-PAVIS/SC3K.git external/sc3k              && git -C external/sc3k checkout ab4c5d1
git clone https://github.com/JackHck/Key-Grid.git external/keygrid         && git -C external/keygrid checkout 744e4ef
git clone https://github.com/qq456cvb/UKPGAN.git external/ukpgan_tf        && git -C external/ukpgan_tf checkout a36d8e5
(cd external/d3feat && for p in ../../patches/d3feat_*.patch; do patch -p1 < $p; done)
(cd external/ukpgan_tf && for p in ../../patches/ukpgan_*.patch; do patch -p1 < $p; done)
```

Environments (CUDA 12.8):

```bash
# USIP
conda create -y -n usip python=3.11
conda run -n usip pip install numpy torch torchvision --index-url https://download.pytorch.org/whl/cu128
conda run -n usip pip install open3d tqdm scipy matplotlib h5py faiss-cpu GPUtil
(cd external/usip/models/index_max_ext && conda run -n usip python setup.py build_ext --inplace)
(cd external/usip/models/ball_query_ext && conda run -n usip python setup.py build_ext --inplace)

# D3Feat
conda create -y -n d3feat python=3.11
conda run -n d3feat pip install numpy==1.24.4 torch --index-url https://download.pytorch.org/whl/cu128
conda run -n d3feat pip install open3d tqdm easydict tensorboardX
(cd external/d3feat/cpp_wrappers/cpp_neighbors && conda run -n d3feat python setup.py build_ext --inplace)
(cd external/d3feat/cpp_wrappers/cpp_subsampling && conda run -n d3feat python setup.py build_ext --inplace)

# SC3K and Key-Grid
conda create -y -n kp_small python=3.11
conda run -n kp_small pip install torch --index-url https://download.pytorch.org/whl/cu128
conda run -n kp_small pip install open3d tqdm hydra-core==1.3.2 omegaconf einops scipy

# UKPGAN
conda create -y -n ukpgan_tf python=3.6
conda run -n ukpgan_tf pip install tensorflow==1.14.0 numpy==1.19.4 tensorpack==0.10.1 omegaconf==2.0.6 \
    tqdm open3d==0.15.2 pybind11==2.9.2
conda install -y -n ukpgan_tf -c conda-forge pcl boost-cpp eigen cmake
E=$(conda run -n ukpgan_tf python -c "import sys; print(sys.prefix)")
(cd external/ukpgan_tf/sdv_src && mkdir -p build && cd build && \
 cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=$E -DPYTHON_EXECUTABLE=$E/bin/python \
   -Dpybind11_DIR=$($E/bin/python -m pybind11 --cmakedir) && make -j8)
mkdir -p external/ukpgan_tf/outputs/universal/tflogs
for f in checkpoint model.index model.data-00000-of-00001; do
  curl -sL -o external/ukpgan_tf/outputs/universal/tflogs/$f \
    https://huggingface.co/qq456cvb/UKPGAN/resolve/main/outputs/universal/tflogs/$f
done
```

## Objects

Training uses the 591 training objects of `objects/train_591.txt`; SC3K and
Key-Grid use 32 keypoints. `D` is the data folder, `S` the output folder.

```bash
D=../data; S=scores
conda run -n usip python adapters/usip_prepare_data.py --data_root $D/objects --train_list train_591.txt --out_root runs/usip_data
conda run -n usip python adapters/usip_train.py --dataset_root runs/usip_data --ckpt_dir runs/usip --epochs 200
conda run -n usip python adapters/usip_infer.py --data_root $D/objects --lists val.txt --ckpt runs/usip/best_net_detector.pth --out_dir $S/objects/usip

conda run -n d3feat python adapters/d3feat_train.py --data_root $D/objects --train_list train_591.txt --out_dir runs/d3feat
conda run -n d3feat python adapters/d3feat_infer.py --data_root $D/objects --lists val.txt --ckpt runs/d3feat/models/model_best_loss.pth --out_dir $S/objects/d3feat

conda run -n kp_small python adapters/sc3k_train.py --data_root $D/objects --train_list train_591.txt --n_kp 32 --out_dir runs/sc3k
conda run -n kp_small python adapters/sc3k_infer.py --data_root $D/objects --lists val.txt --n_kp 32 --ckpt runs/sc3k/best.pth --out_dir $S/objects/sc3k

conda run -n kp_small python adapters/keygrid_train.py --data_root $D/objects --train_list train_591.txt --n_kp 32 --out_dir runs/keygrid
conda run -n kp_small python adapters/keygrid_infer.py --data_root $D/objects --lists val.txt --n_kp 32 --ckpt runs/keygrid/best.pt --out_dir $S/objects/keygrid

conda run -n ukpgan_tf python adapters/ukpgan_infer.py --data_root $D/objects --lists val.txt --out_dir $S/objects/ukpgan
```

## Real scenes

The same steps on the training crops (`scenes/train.txt`, 60 epochs), with
128 keypoints for SC3K and Key-Grid, scoring the test crops:

```bash
conda run -n usip python adapters/usip_prepare_data.py --data_root $D/scenes --out_root runs/usip_data_scenes
conda run -n usip python adapters/usip_train.py --dataset_root runs/usip_data_scenes --ckpt_dir runs/usip_scenes --epochs 60
conda run -n usip python adapters/usip_infer.py --data_root $D/scenes --lists test.txt --ckpt runs/usip_scenes/best_net_detector.pth --out_dir $S/scenes/usip

conda run -n d3feat python adapters/d3feat_train.py --data_root $D/scenes --out_dir runs/d3feat_scenes
conda run -n d3feat python adapters/d3feat_infer.py --data_root $D/scenes --lists test.txt --ckpt runs/d3feat_scenes/models/model_best_loss.pth --out_dir $S/scenes/d3feat

conda run -n kp_small python adapters/sc3k_train.py --data_root $D/scenes --n_kp 128 --out_dir runs/sc3k_scenes
conda run -n kp_small python adapters/sc3k_infer.py --data_root $D/scenes --lists test.txt --n_kp 128 --ckpt runs/sc3k_scenes/best.pth --out_dir $S/scenes/sc3k

conda run -n kp_small python adapters/keygrid_train.py --data_root $D/scenes --n_kp 128 --out_dir runs/keygrid_scenes
conda run -n kp_small python adapters/keygrid_infer.py --data_root $D/scenes --lists test.txt --n_kp 128 --ckpt runs/keygrid_scenes/best.pt --out_dir $S/scenes/keygrid

conda run -n ukpgan_tf python adapters/ukpgan_infer.py --data_root $D/scenes --lists test.txt --max_points 50000 --out_dir $S/scenes/ukpgan
```

`--scores` of `scripts/eval_objects.py` and `scripts/eval_scenes.py` takes these folders
in place of the ones in the data folder.
