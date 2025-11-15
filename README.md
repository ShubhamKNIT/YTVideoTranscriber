# YouTube Video Transcriber

A powerful tool for transcribing YouTube videos using OpenAI's Whisper model and summarizing transcripts using local LLMs via Ollama.

## Features

- **High-Quality Transcription**: Uses Whisper Large model for accurate transcription
- **GPU Acceleration**: Supports CUDA/GPU for faster processing
- **Chunked Processing**: Handles long videos by splitting audio into manageable chunks
- **Multiple Output Formats**: Generates both `.txt` and `.srt` (subtitle) files
- **AI-Powered Summarization**: Summarizes transcripts using Ollama LLMs (llama3.2, etc.)
- **Flexible Querying**: Query and analyze video content using LLMs

## Prerequisites

- Python 3.8+
- FFmpeg (automatically installed via pip)
- (Optional) Google Colab account for free GPU access
- (Optional) Ollama installed locally for summarization features

### Install Ollama (for local summarization)

Follow instructions at [ollama.ai](https://ollama.ai)

```bash
# Pull the model
ollama pull llama3.2
```

> **Note**: The transcription notebook is optimized for Google Colab with free GPU support. The summarization script uses local Ollama models by default, but you can modify it to use cloud-based LLM APIs if preferred.

## Installation

1. **Clone the repository:**
```bash
git clone https://github.com/ShubhamKNIT/YTVideoTranscriber.git
cd YTVideoTranscriber
```

2. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

Additional packages for notebook (or run directly in Google Colab):
```bash
pip install yt-dlp openai-whisper pydub ffmpeg-python torch
```

For local summarization:
```bash
pip install langchain-ollama
```

> **Recommended**: Use Google Colab for transcription to access free GPU resources. Simply upload `YT_Transcribe.ipynb` to Colab and run it there.

## Usage

### Step 1: Transcribe YouTube Video

Use the Jupyter notebook `YT_Transcribe.ipynb` to transcribe videos:

**Option A: Google Colab (Recommended - Free GPU)**
1. Upload `YT_Transcribe.ipynb` to [Google Colab](https://colab.research.google.com/)
2. Enable GPU: Runtime → Change runtime type → GPU
3. Run all cells and enter your YouTube URL when prompted
4. Download the generated transcript files from the `transcripts/` folder

**Option B: Local Jupyter**
1. Open the notebook: `jupyter notebook YT_Transcribe.ipynb`
2. Run all cells and enter your YouTube URL when prompted

The script will:
- Download the audio from YouTube
- Convert to WAV format (16kHz mono)
- Split into 5-minute chunks
- Transcribe using Whisper Large model
- Generate `full_transcript.txt` and `full_transcript.srt` in `transcripts/`

**Output Structure:**
```
downloads/          # Downloaded audio files
audio/             # Converted WAV files
chunks/            # Split audio chunks
transcripts/       # Final transcription files
  ├── full_transcript.txt
  └── full_transcript.srt
```

### Step 2: Summarize or Query Transcript

Use `summarize_transcript.py` to process transcripts with **local Ollama models**:

```python
from summarize_transcript import TranscriptSummarizer

# Initialize summarizer with local Ollama
summarizer = TranscriptSummarizer(
    model_name="llama3.2:latest",
    temperature=0.3,
    chunk_size=1200
)

# Summarize transcript
summarizer.summarize_file(
    input_file="transcripts/full_transcript.srt",
    output_file="summary/final_summary.md",
    super_summary=True  # Performs second-pass for better coherence
)
```

**Run directly:**
```bash
python summarize_transcript.py
```

> **Using Cloud LLMs**: The script uses local Ollama by default for privacy and cost savings. To use cloud-based APIs (OpenAI, Anthropic, etc.), modify the `TranscriptSummarizer` class to use `langchain-openai` or `langchain-anthropic` instead.

The summary will be saved in the `summary/` directory with structured sections:
- Title/Topic
- Key Concepts
- Important Examples
- Step-by-Step Processes
- Key Insights
- Further Considerations

## Configuration

### Transcription Settings

Edit the notebook to customize:
- **Model size**: `"tiny"`, `"base"`, `"small"`, `"medium"`, `"large"` (default: `"large"`)
- **Chunk length**: Default is 5 minutes (`5*60*1000` ms)
- **Audio quality**: Adjust in `download_audio()` function

### Summarization Settings

Customize in `TranscriptSummarizer`:
- **model_name**: Choose any Ollama model (`"llama3.2:latest"`, `"mistral"`, etc.)
- **temperature**: Control randomness (0.0-1.0, default: 0.3)
- **chunk_size**: Words per chunk for processing (default: 1200)
- **super_summary**: Enable second-pass summarization for long videos

## Project Structure

```
VideoTranscriber/
├── YT_Transcribe.ipynb      # Main transcription notebook
├── summarize_transcript.py  # LLM summarization script
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── downloads/              # Downloaded audio
├── audio/                  # Processed WAV files
├── chunks/                 # Audio chunks
├── transcripts/            # Transcription outputs
└── summary/                # Summary outputs
```

## Future Enhancements

- [ ] **Interactive Chat Interface**: Chat with video content using RAG (Retrieval-Augmented Generation)
- [ ] **Timestamp-aware Querying**: Ask questions with timestamp references

## Troubleshooting

**Issue: "CUDA out of memory"**
- Use a smaller Whisper model: `"medium"` or `"base"`
- Reduce chunk length in `split_audio()`

**Issue: "FFmpeg not found"**
- Ensure FFmpeg is installed and in your PATH
- Test with: `ffmpeg -version`

**Issue: Ollama connection error**
- Ensure Ollama is running: `ollama serve`
- Check model is downloaded: `ollama list`

## License

MIT License - feel free to use and modify!

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

## Author

**Shubham Kumar**
- GitHub: [@ShubhamKNIT](https://github.com/ShubhamKNIT)

## Acknowledgments

- [OpenAI Whisper](https://github.com/openai/whisper) - Speech recognition model
- [yt-dlp](https://github.com/yt-dlp/yt-dlp) - YouTube downloader
- [Ollama](https://ollama.ai) - Local LLM runtime
- [LangChain](https://langchain.com) - LLM framework
