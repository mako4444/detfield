# DetField

Code for the experiments of Chapter 3, *Learning Image Detectability as a Continuous
3D Field*, of the PhD thesis *Image Detectability as 3D Saliency for Visual Localization*
(Han Sun). The chapter is based on the paper https://arxiv.org/abs/2611.34108.
DetField predicts, for every location on a point cloud, how likely a 2D detector is to
respond there in an image. The scripts below reproduce the experiments of the chapter.

## Setup

```bash
conda env create -f environment.yml
conda activate detfield
```

The results of the thesis were produced on an RTX 5090 with this environment. On other
hardware, the score-based baselines on real scenes can differ by about one point, because
tied scores are ordered differently; the DetField results are unaffected.

The 2D detectors use the weights released by their authors:

```bash
mkdir -p weights
curl -L -o weights/superpoint_v1.pth \
  https://github.com/magicleap/SuperPointPretrainedNetwork/raw/master/superpoint_v1.pth
curl -L -o weights/d2_tf.pth https://dusmanu.com/files/d2-net/d2_tf.pth
```

## Data

The data is on Zenodo, https://doi.org/10.5281/zenodo.24571289. From the repository root,

```bash
bash scripts/download_data.sh
```

downloads the archives (2.5 GB), checks them and unpacks them into `data/`, which then contains

| Folder | Content |
|---|---|
| `weights/` | all DetField models of the chapter |
| `objects/` | the 66 held-out ShapeNet objects (point cloud, features, baked target) |
| `object_scores/` | per-point scores of the learned baselines and of the Harris-3D variants on the held-out objects |
| `scenes/` | the 30 SceneFun3D evaluation crops (point cloud, features); `test.txt` lists the 24 test crops |
| `scene_fields/`, `scene_scores/` | fields of the DetField models and baseline scores on the 24 test crops |
| `sparse_objects/`, `sparse_scenes/` | the test sets of Section 3.9 |

Two public datasets are also needed:

* ShapeNetCore.v2 (https://shapenet.org), passed as `--shapenet_root`. The query
  views are rendered from its meshes.
* SceneFun3D (https://scenefun3d.github.io), passed as `--scenefun3d`, laid out as
  `<root>/<visit>/<video>/` with the assets `hires_wide`, `hires_depth`,
  `hires_wide_intrinsics` and `hires_poses`. The visits and videos are listed in
  `splits/scenefun3d_*.txt`.

In the commands below, `SN` is the ShapeNet root, `SF` the SceneFun3D root, and
results are written to `results/`.

## Experiments

Each block produces the result named in its heading. The tables are printed as
LaTeX together with the paired differences quoted in the text.

### Objects: Tables 3.1 and 3.2 (Section 3.7)

```bash
B="usip=data/object_scores/usip,ukpgan=data/object_scores/ukpgan,d3feat=data/object_scores/d3feat"
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects.pth --offsets 5,10,20 --k_list 32,16,8 --nms_radius_3d 0.05 \
  --methods detfield,baked_target,harris3d,iss,fps,random,usip,ukpgan,d3feat,sc3k,keygrid \
  --scores $B,sc3k=data/object_scores/sc3k,keygrid=data/object_scores/keygrid --out results/objects_hit.csv
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects.pth \
  --methods detfield,baked_target,ref_oracle,harris3d,iss,fps,random,usip,ukpgan,d3feat \
  --scores $B --out results/objects_loc.csv
python tables/objects.py hit results/objects_hit.csv
python tables/objects.py loc results/objects_loc.csv
```

Harris-3D with other neighborhoods (Section 3.7):

```bash
H="h_knn128=data/object_scores/h_knn128,h_knn512=data/object_scores/h_knn512,h_r002=data/object_scores/h_r002,h_r004=data/object_scores/h_r004,h_r008=data/object_scores/h_r008"
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects.pth --offsets 5,10,20 --k_list 32,16,8 --nms_radius_3d 0.05 \
  --methods harris3d,h_knn128,h_knn512,h_r002,h_r004,h_r008 --scores $H --out results/objects_harris_hit.csv
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects.pth \
  --methods harris3d,h_knn128,h_knn512,h_r002,h_r004,h_r008 --scores $H --out results/objects_harris_loc.csv
python tables/objects.py tuned results/objects_hit.csv results/objects_loc.csv \
  results/objects_harris_hit.csv results/objects_harris_loc.csv
```

The score files come from `python scripts/harris_variants.py --kind objects --root data/objects --list data/objects/val.txt --out data/object_scores`.

### Real scenes: Table 3.3 (Section 3.8)

```bash
F=data/scene_fields; C=data/scene_scores
python scripts/eval_scenes.py --crops_root data/scenes --list data/scenes/test.txt --scenefun3d $SF \
  --methods detfield,harris3d,iss,random,usip,ukpgan,d3feat,sc3k,keygrid \
  --scores detfield=$F/detfield,usip=$C/usip,ukpgan=$C/ukpgan,d3feat=$C/d3feat,sc3k=$C/sc3k,keygrid=$C/keygrid \
  --out results/scenes
python tables/scenes.py main results/scenes
python tables/scenes.py pose results/scenes          # pose error at K = 80 (Section 3.8.2)
```

`--shard i/n` splits the crops over n processes. The field `scene_fields/detfield`
is the scene model averaged over four poses and two encoder subsets:

```bash
python scripts/export_fields.py --crops_root data/scenes --list data/scenes/test.txt \
  --ckpt data/weights/detfield_scenes.pth --out results/fields/detfield
```

Harris-3D with other neighborhoods (Section 3.8):

```bash
python scripts/eval_scenes.py --crops_root data/scenes --list data/scenes/test.txt --scenefun3d $SF \
  --methods detfield,harris3d,h_knn16,h_knn64,h_knn128,h_r20mm,h_r40mm,h_r80mm \
  --scores detfield=$F/detfield,h_knn16=$C/h_knn16,h_knn64=$C/h_knn64,h_knn128=$C/h_knn128,h_r20mm=$C/h_r20mm,h_r40mm=$C/h_r40mm,h_r80mm=$C/h_r80mm \
  --out results/scenes_harris
python tables/scenes.py tuned results/scenes_harris
```

### Sparse objects: Figure 3.9 and the registered test (Section 3.9.1)

```bash
A="--source sparse_objects --objects data/sparse_objects --list data/sparse_objects/test.txt --shapenet_root $SN --ckpt data/weights/detfield_objects.pth"
python scripts/eval_sparse_objects.py $A --spacings 0.02,0.03,0.04 \
  --arms detfield,harris_k8,harris_k16,charris_k8,charris_k16,random,iss_r1.5,iss_r2.5,iss_r4 --out results/sparse_objects_a.csv
python scripts/eval_sparse_objects.py $A --spacings 0.01,0.05,0.06 \
  --arms detfield,harris_k8,harris_k16,harris_k32,charris_k8,charris_k16,random,iss_r1.5,iss_r2.5,iss_r4 --out results/sparse_objects_b.csv
python tables/sparse.py objects_test test results/sparse_objects_a.csv
python tables/sparse.py objects_figure results/sparse_trend.pdf "results/sparse_objects_*.csv"

# the same test on the 66 held-out objects of Section 3.7
python scripts/eval_sparse_objects.py --source objects --objects data/objects --list data/objects/val.txt \
  --shapenet_root $SN --ckpt data/weights/detfield_objects.pth --spacings 0.02,0.03,0.04 \
  --arms detfield,harris_k8,charris_k8,random --out results/sparse_heldout.csv
python tables/sparse.py objects_test heldout results/sparse_heldout.csv
```

`--shard i/n` splits the objects over n processes.

### Sparse real scenes: Table 3.4 (Section 3.9.2)

```bash
python scripts/sparse_scene_arms.py --crops_root data/sparse_scenes --list data/sparse_scenes/test.txt \
  --spacings 50,100 --ckpt data/weights/detfield_scenes_sparse.pth --out results/sparse_arms
python scripts/eval_sparse_scenes.py --crops_root data/sparse_scenes --list data/sparse_scenes/test.txt \
  --scenefun3d $SF --arms_root results/sparse_arms \
  --arms detfield_pts_s50,harris_k8_s50,charris_k8_s50,detfield_cand_s100,harris_k8_s100,charris_k8_s100 \
  --out results/sparse_scenes
python tables/sparse.py scenes results/sparse_scenes
```

### Unseen 2D detector: Table 3.5 (Section 3.10)

```bash
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects.pth --detector d2net \
  --methods detfield,baked_target,ref_oracle,harris3d,iss,fps,random,usip,ukpgan,d3feat \
  --scores $B --out results/objects_loc_d2net.csv
python tables/objects.py d2net results/objects_loc_d2net.csv
```

### Ablations: Table 3.6 (Section 3.11)

```bash
F=data/scene_fields
python scripts/eval_scenes.py --crops_root data/scenes --list data/scenes/test.txt --scenefun3d $SF \
  --methods full,noq,nofeat,hin,hinr,rend,prior,single,harris3d \
  --scores full=$F/ablation_full,noq=$F/ablation_noq,nofeat=$F/ablation_nofeat,hin=$F/ablation_hin,hinr=$F/ablation_hinr,rend=$F/ablation_rend,prior=$F/ablation_prior,single=$F/ablation_single \
  --out results/ablation
python tables/scenes.py ablation results/ablation
```

The fields come from the models in `data/weights/ablation/` with
`scripts/export_fields.py` (`--rots 1 --seeds 1` for `single`, from the full model).
They read the features `harris_feat`, `gf_h16` and `gf_h64` (`hin`, `hinr`) or the
nine features of the scene model.

The same per-query features on objects (Section 3.11.5):

```bash
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects_nofeat.pth --methods detfield \
  --offsets 5,10,20 --k_list 32,16,8 --nms_radius_3d 0.05 --out results/objects_nofeat_hit.csv
python scripts/eval_objects.py --objects data/objects --list data/objects/val.txt --shapenet_root $SN \
  --ckpt data/weights/detfield_objects_nofeat.pth --methods detfield --out results/objects_nofeat_loc.csv
python tables/objects.py features results/objects_hit.csv results/objects_loc.csv \
  results/objects_nofeat_hit.csv results/objects_nofeat_loc.csv
```

## Training

The released weights in `data/weights/` were produced by the commands below (seed 42);
the training data is not part of the data release. The features of the training
samples are computed first:

```bash
python scripts/bake_features.py --root data/objects --list data/objects/train.txt
python scripts/bake_features.py --root data/scenes --list data/scenes/train.txt --harris
```

Objects (Section 3.5): the first stage on 591 objects for 30 epochs of a
100-epoch cosine schedule, then 30 epochs with the per-point features.

```bash
FEAT=gf_fro16.npy,gf_fro32.npy,gf_fro64.npy,gf_g2_16.npy,gf_g2_32.npy,gf_g2_64.npy,gf_sv16.npy,gf_sv32.npy,gf_sv64.npy
python scripts/train.py --data_root data/objects --train_list train_591.txt --target sal_target.npy \
  --epochs 100 --val_every 1 --save_every 10 --out runs/objects_stage1        # keep detfield_ep030.pth
python scripts/train.py --data_root data/objects --target sal_target.npy --features $FEAT --qfeat \
  --init_from runs/objects_stage1/detfield_ep030.pth --epochs 30 --out runs/objects
python scripts/train.py --data_root data/objects --target sal_target.npy \
  --init_from runs/objects_stage1/detfield_ep030.pth --epochs 30 --out runs/objects_nofeat
```

Real scenes (Section 3.5): 160 epochs from the first object stage.

```bash
SCENE="--data_root data/scenes --num_points 8192 --batch_size 4 --rot_deg 180 --trans 0.05 --noise 0.005 \
  --downsample_min 0.5 --val_every 20 --save_every 40 --init_from runs/objects_stage1/detfield_ep030.pth"
python scripts/train.py $SCENE --target sal_target.npy --features $FEAT --qfeat --epochs 160 --out runs/scenes
```

The ablation models (Table 3.6) use the same settings for 80 epochs, changing one item:

```bash
HIN=harris_feat.npy,gf_h16.npy,gf_h64.npy,gf_sv16.npy,gf_sv32.npy,gf_sv64.npy
python scripts/train.py $SCENE --epochs 80 --target sal_target.npy   --features $FEAT --qfeat --out runs/abl_full
python scripts/train.py $SCENE --epochs 80 --target sal_target.npy   --features $FEAT         --out runs/abl_noq
python scripts/train.py $SCENE --epochs 80 --target sal_target.npy                            --out runs/abl_nofeat
python scripts/train.py $SCENE --epochs 80 --target sal_target.npy   --features $HIN  --qfeat --out runs/abl_hin
python scripts/train.py $SCENE --epochs 80 --target sal_rendered.npy --features $HIN  --qfeat --out runs/abl_hinr
python scripts/train.py $SCENE --epochs 80 --target sal_rendered.npy --features $FEAT --qfeat --out runs/abl_rend
python scripts/train.py $SCENE --epochs 80 --target sal_prior.npy    --features $FEAT --qfeat --out runs/abl_prior
```

Sparse maps (Section 3.9.2): 90 epochs from the scene model.

```bash
python scripts/train_sparse.py --data_root data/scenes --init_from runs/scenes/detfield_ep160.pth --out runs/scenes_sparse
```

The photographic target of the real scenes (`sal_target.npy`, `sal_prior.npy`) is
baked from the SceneFun3D photographs of the training videos:

```bash
python scripts/bake_photo_target.py --crops_root data/scenes --list data/scenes/train.txt --scenefun3d $SF --out results/photo
python scripts/make_scene_targets.py --crops_root data/scenes --lists data/scenes/train.txt data/scenes/val.txt \
  --photo_root results/photo --prior
```

Training runs on the GPU use non-deterministic scatter operations, so a retrained
model differs slightly from the released one; Appendix A.6 of the thesis gives the
size of this effect.

## Baselines

`baselines/` reproduces the score files of the learned 3D keypoint methods.

## License

See `LICENSE`.
