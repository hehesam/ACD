# ACD - AI Art Generation Toolkit

A comprehensive collection of AI art generation notebooks using state-of-the-art diffusion models, IP-Adapter techniques, and custom training methods.

## 🔬 Research Background

This repository represents research work conducted in collaboration with Prof. Shahtalebi on style transfer with GANs and Diffusion Models. The primary objective was to preserve facial identity across multiple image generations while exploring various artistic styles. Through extensive evaluation of IP-Adapters and LoRA configurations, this work demonstrates parameter-efficient tuning techniques fine-tuned on Colab's L4 GPU. While high computational requirements made large-scale generation impractical, this research significantly deepened expertise in Diffusion pipelines and parameter-efficient tuning methodologies.

## 📁 Repository Structure

### 01_Core_Models
Core diffusion model implementations for text-to-image generation.

- **Flux_1_0_Text_to_Image.ipynb** - Implementation of Flux 1.0 diffusion model for high-quality text-to-image generation
- **SDXL_Turbo_Fast_Generation.ipynb** - SDXL Turbo model for rapid image generation with reduced inference steps

### 02_Face_Generation
Face-controlled image generation using IP-Adapter FaceID techniques with various artistic styles. This collection implements the core research objective of preserving facial identity across multiple image generations while applying different artistic styles.

- **IP_Adapter_FaceID_Basic.ipynb** - Basic IP-Adapter FaceID implementation for face-controlled image generation
- **IP_Adapter_FaceID_Archer_Style.ipynb** - Archer animation style face generation
- **IP_Adapter_FaceID_Disney_Style.ipynb** - Classic Disney animation style face generation
- **IP_Adapter_FaceID_Ghibli_Style.ipynb** - Studio Ghibli animation style face generation
- **IP_Adapter_FaceID_Realistic_Vision.ipynb** - Realistic photographic style face generation
- **IP_Adapter_FaceID_Plus_V2.ipynb** - Advanced IP-Adapter FaceID Plus V2 implementation
- **IP_Adapter_FaceID_Portrait.ipynb** - Portrait-focused face generation
- **IP_Adapter_FaceID_Portrait_V2.ipynb** - Enhanced portrait generation (Version 2)
- **IP_Adapter_FaceID_Portrait_XL.ipynb** - High-resolution portrait generation using XL models
- **IP_Adapter_SDXL_Plus_Face_Demo.ipynb** - SDXL Plus face generation demonstration

### 03_Background_Generation
Background and environment generation using various image-to-image transformation techniques.

- **Background_3D_Style_Image2Image.ipynb** - 3D styled background generation
- **Background_Ghibli_Style_Image2Image.ipynb** - Studio Ghibli style background transformation
- **Background_Realistic_Vision_Image2Image.ipynb** - Realistic vision background generation
- **Background_SDXL_Image2Image.ipynb** - SDXL-based background transformation
- **Background_SDXL_Turbo.ipynb** - Fast background generation using SDXL Turbo
- **Background_Experimental.ipynb** - Experimental background generation techniques

### 04_Model_Training
Custom model training using DreamBooth and LoRA techniques for personalized AI art generation. These notebooks implement parameter-efficient tuning methodologies that were extensively evaluated as part of the facial identity preservation research.

- **DreamBooth_Custom_Training.ipynb** - Complete DreamBooth training pipeline for custom subjects
- **LoRA_Basic_Training.ipynb** - Basic LoRA (Low-Rank Adaptation) training implementation
- **LoRA_Training_v1.ipynb** - LoRA training version 1
- **LoRA_Training_v2.ipynb** - LoRA training version 2 with improvements
- **LoRA_Training_v3.ipynb** - LoRA training version 3 with advanced features
- **LoRA_Training_v4.ipynb** - LoRA training version 4 optimization
- **LoRA_Training_v5.ipynb** - LoRA training version 5 latest features
- **LoRA_Training_v5_alt.ipynb** - Alternative LoRA training v5 approach
- **LoRA_Training_v6.ipynb** - LoRA training version 6 final implementation
- **Background_Training_v1.ipynb** - Specialized background training techniques

### 05_Image_Editing
Advanced image editing capabilities including inpainting and mask-based editing.

- **Inpainting_Complete_Demo.ipynb** - Comprehensive inpainting demonstration with multiple techniques
- **Masks/** - Directory containing mask files and related assets for image editing

### 06_User_Interfaces
Interactive user interfaces and demos for easy access to AI art generation capabilities.

- **IP_Adapter_UI_Interface.ipynb** - Primary IP-Adapter user interface
- **IP_Adapter_UI_Advanced.ipynb** - Advanced IP-Adapter interface with extended features
- **UI_IPAdapter_Final.ipynb** - Final polished IP-Adapter user interface
- **Final_UI_Demo.ipynb** - Complete demonstration UI showcasing all capabilities

### 07_Pose_Control
Pose-controlled image generation for maintaining specific character poses and positions.

- **Pose_Conditioning_Standard.ipynb** - Standard pose conditioning implementation
- **Pose_Conditioning_SDXL.ipynb** - SDXL-based pose conditioning for high-resolution outputs

### 08_Results_And_Comparisons
Output results, comparisons, and evaluation metrics for different models and techniques.

- **AIArt_results/** - Generated artwork results organized by scheduler type:
  - **DPMSolverMultistepScheduler/** - Results using DPM Solver scheduler
  - **EulerDiscreteScheduler/** - Results using Euler Discrete scheduler
  - **LCMScheduler/** - Results using LCM scheduler
  - **PNDMScheduler/** - Results using PNDM scheduler
- **Results/** - Additional result comparisons:
  - **kandinsky-2-2-decoder/** - Kandinsky model results with various schedulers
  - **SDXL_Turbo/** - SDXL Turbo specific results

## 🚀 Getting Started

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended)
- 12GB+ VRAM for optimal performance

### Required Libraries
```bash
pip install diffusers
pip install transformers
pip install torch torchvision
pip install accelerate
pip install xformers
pip install ip_adapter
pip install peft
pip install insightface
pip install onnxruntime-gpu
pip install gradio
pip install matplotlib
pip install pillow
```

### Quick Start Guide

1. **For Text-to-Image Generation**: Start with notebooks in `01_Core_Models/`
2. **For Face-Controlled Generation**: Explore `02_Face_Generation/` notebooks
3. **For Custom Training**: Use notebooks in `04_Model_Training/`
4. **For Interactive Use**: Try the interfaces in `06_User_Interfaces/`

## 📖 Usage Examples

### Basic Text-to-Image
```python
from diffusers import AutoPipelineForText2Image
import torch

pipeline = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo", 
    torch_dtype=torch.float16
).to("cuda")

image = pipeline("A beautiful sunset over mountains").images[0]
```

### Face-Controlled Generation
Use the IP-Adapter FaceID notebooks to generate images while maintaining facial identity across different styles and scenarios.

### Custom Training
The LoRA and DreamBooth notebooks provide complete pipelines for training custom models on your specific subjects or styles.

## 🔧 Model Support

### Supported Base Models
- **SDXL (Stable Diffusion XL)** - High-resolution generation
- **SDXL Turbo** - Fast generation with fewer steps
- **Flux 1.0** - Latest generation diffusion model
- **Realistic Vision V4** - Photorealistic outputs
- **Custom fine-tuned models** - Various artistic styles

### Supported Techniques
- **IP-Adapter** - Image prompt adaptation
- **FaceID** - Identity-preserving face generation
- **LoRA** - Low-rank adaptation training
- **DreamBooth** - Custom subject training
- **ControlNet** - Pose and structure control
- **Inpainting** - Image editing and completion

## 📊 Performance Notes

- **SDXL models** require ~12GB VRAM for optimal performance
- **Turbo variants** trade some quality for 4-8x faster generation
- **LoRA training** typically requires 2-4 hours on modern GPUs
- **DreamBooth training** may take 6-12 hours depending on dataset size
- **Research Context**: These notebooks were developed and tested primarily on Colab's L4 GPU, with computational limitations constraining large-scale generation but enabling effective research into diffusion pipelines and parameter-efficient tuning

## 🤝 Contributing

This repository represents a comprehensive exploration of AI art generation techniques developed through research collaboration with Prof. Shahtalebi. Each notebook is self-contained and includes detailed explanations of the implemented methods, with particular focus on style transfer using GANs and Diffusion Models for facial identity preservation. The work demonstrates practical applications of IP-Adapter evaluations and LoRA configurations in parameter-efficient tuning scenarios.

## 📝 License

Please ensure compliance with the respective model licenses when using these implementations in your projects.

## 🙏 Acknowledgments

Built using models and techniques from:
- Stability AI (SDXL)
- IP-Adapter team
- Diffusers library
- Various open-source diffusion model implementations

---

**Note**: Most notebooks are designed to run in Google Colab with drive mounting. Adjust file paths accordingly for local execution.