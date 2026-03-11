# Real-time Grounding with Qwen3.5-4B

A high-performance real-time object detection and grounding application using the **Qwen3.5-4B** vision-language model. This project processes video input, detects specific objects based on user prompts, and provides an interactive UI for control and visualization.

## Features

- **Real-time Inference**: Optimized for GPU execution using `cuda` and `torch.float16`.
- **Dynamic Prompting**: Change the target object prompt on-the-fly via the GUI.
- **Multimodal Visualization**:
  - **Live Feed**: Clean video stream.
  - **Detections**: Inference frame with bounding boxes and labels.
  - **Crops Grid**: Dynamic grid showing high-resolution crops of detected objects.
- **Interactive Control**: Adjust image quality (resize) and system prompts in real-time.
- **Robust Parsing**: Advanced JSON and Regex-based parsing to handle model outputs and truncated responses.

## Tech Stack

- **Model**: [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)
- **Frameworks**: PyTorch, Transformers
- **Computer Vision**: OpenCV, PIL
- **UI**: Tkinter
- **Hardware**: NVIDIA GPU with CUDA support (Optimized for GTX 1080 Ti+)

## Setup

1. **Clone the repository**:
   ```bash
   git clone <repository-url>
   cd Grounding
   ```

2. **Create and activate a virtual environment**:
   ```bash
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare Video Input**:
   Place a video file named `input.mp4` in the root directory.

## Usage

Run the application with an optional initial target prompt:

```bash
python venv/app.py "person"
```

### Controls
- **Image Quality**: Dropdown to select the maximum size for inference (higher quality = slower inference).
- **Target Prompt**: Enter the object you want the model to ground (e.g., "chair", "bottle", "keyboard").
- **System Prompt**: Fine-tune the model's instruction for bounding box format.
- **Raw Response**: Real-time view of the model's raw JSON output.

## Implementation Details

- **No-Think Mode**: Custom processor patching to disable "thinking" blocks for faster, more direct responses.
- **Threading**: Separate threads for video capture, model inference, and UI rendering to ensure a smooth experience.
- **Memory Management**: Real-time VRAM monitoring logged to the console.

## License

MIT
