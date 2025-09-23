# Quick Start

### Install dependency packpages
step 1. mmcv
```bash
git clone git@sh-code.mthreads.com:ai/mmcv_ai.git
cd mmcv
export FORCE_MUSA=1
git checkout v1.4.0_musa
pip install ./
cd ..
```

step 2. mmdet & mmseg
```bash
git clone https://github.com/sunyanguomt/mmdetection.git
cd mmdetection
git checkout v2.14.0_musa
pip instell ./
cd ..

git clone https://github.com/sunyanguomt/mmsegmentation.git
cd mmsegmentation
git checkout v0.14.1_musa
pip install ./

```

### Compile the deformable_aggregation CUDA op
```bash
git clone git@sh-code.mthreads.com:ai/sparsedrive.git
cd SparseDrive
pip3 install --upgrade pip
pip3 install -r requirement.txt
cd projects/mmdet3d_plugin/ops
python3 setup.py develop
cd ../../../
```

### Prepare the data
Download the [NuScenes dataset](https://www.nuscenes.org/nuscenes#download) and CAN bus expansion, put CAN bus expansion in /path/to/nuscenes, create symbolic links.
```bash
cd ${sparsedrive_path}
mkdir data
ln -s path/to/nuscenes ./data/nuscenes
```

Pack the meta-information and labels of the dataset, and generate the required pkl files to data/infos. Note that we also generate map_annos in data_converter, with a roi_size of (30, 60) as default, if you want a different range, you can modify roi_size in tools/data_converter/nuscenes_converter.py.
```bash
sh scripts/create_data.sh
```

### Generate anchors by K-means
Gnerated anchors are saved to data/kmeans and can be visualized in vis/kmeans.
```bash
sh scripts/kmeans.sh
```


### Download pre-trained weights
Download the required backbone [pre-trained weights](https://download.pytorch.org/models/resnet50-19c8e357.pth).
```bash
mkdir ckpt
wget https://download.pytorch.org/models/resnet50-19c8e357.pth -O ckpt/resnet50-19c8e357.pth
```

### Commence training and testing
```bash
# train
sh scripts/train.sh

# test
sh scripts/test.sh
```

### Visualization
```
sh scripts/visualize.sh
```
