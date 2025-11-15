import os
import re
from typing import List
from langchain_ollama.chat_models import ChatOllama
from langchain.schema import SystemMessage, HumanMessage

class TranscriptSummarizer:
    def __init__(self, model_name: str = "llama3.2:latest", temperature: float = 0.3, chunk_size: int = 1500):
        """
        Initialize the summarizer with Ollama model, temperature, and chunk size.
        """
        self.model_name = model_name
        self.temperature = temperature
        self.chunk_size = chunk_size
        self.llm = ChatOllama(model=self.model_name, temperature=self.temperature)
        self.system_prompt = """
        You are an expert content summarizer. 
        Create professional, structured summaries suitable for study or documentation.
        Follow these guidelines:
        1. Summary Type: Professional, concise, and easy to read.
        2. Structure:
           - Title / Topic
           - Key Concepts
           - Important Examples or Case Studies
           - Step-by-Step Processes (if any)
           - Key Insights or Takeaways
           - Questions / Further Considerations (optional)
        3. Tone: Clear, neutral, and formal.
        4. Formatting:
           - Use bullet points for key concepts and examples.
           - Number steps if describing a process.
           - Highlight technical terms or definitions clearly.
        """

    # -----------------------------
    # 1️⃣ Read and clean transcript
    # -----------------------------
    def read_srt(self, file_path: str) -> str:
        """
        Reads a .srt or .txt file and extracts clean text, removing timestamps and line numbers.
        """
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        lines = content.splitlines()
        text_lines = []
        for line in lines:
            if line.strip().isdigit():
                continue
            if re.match(r"\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}", line):
                continue
            if line.strip():
                text_lines.append(line.strip())
        
        return " ".join(text_lines)

    # -----------------------------
    # 2️⃣ Chunk text
    # -----------------------------
    def chunk_text(self, text: str) -> List[str]:
        """
        Splits text into chunks of approximately `chunk_size` words.
        """
        words = text.split()
        chunks = []
        for i in range(0, len(words), self.chunk_size):
            chunks.append(" ".join(words[i:i+self.chunk_size]))
        return chunks

    # -----------------------------
    # 3️⃣ Summarize a single chunk
    # -----------------------------
    def summarize_chunk(self, chunk: str) -> str:
        """
        Summarizes a single text chunk using Ollama and system prompt.
        """
        messages = [
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=chunk)
        ]
        response = self.llm.invoke(messages)
        return response.content

    # -----------------------------
    # 4️⃣ Summarize full transcript
    # -----------------------------
    def summarize_file(self, file_path: str, output_file: str, super_summary: bool = False):
        """
        Summarizes the transcript file and saves the final summary to output_file.
        If super_summary=True, performs a second-pass summary for all chunks.
        """
        # Ensure output folder exists
        os.makedirs(os.path.dirname(output_file), exist_ok=True)

        print("📄 Reading transcript...")
        full_text = self.read_srt(file_path)

        print("✂️ Splitting transcript into chunks...")
        chunks = self.chunk_text(full_text)
        print(f"Total chunks: {len(chunks)}")

        # Summarize each chunk
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            print(f"📝 Summarizing chunk {i+1}/{len(chunks)}...")
            chunk_summary = self.summarize_chunk(chunk)
            chunk_summaries.append(chunk_summary)

        # Combine all chunk summaries
        final_summary = "\n\n".join(chunk_summaries)

        # Optional: second-pass super-summary
        if super_summary and len(chunk_summaries) > 1:
            print("🌀 Performing second-pass super-summary...")
            combined_chunks = "\n\n".join(chunk_summaries)
            final_summary = self.summarize_chunk(combined_chunks)

        # Save final summary
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(final_summary)

        print(f"✅ Final professional summary saved: {output_file}")


# -----------------------------
# 5️⃣ Example usage
# -----------------------------
if __name__ == "__main__":
    summarizer = TranscriptSummarizer(model_name="llama3.2:latest", temperature=0.3, chunk_size=1200)
    input_file = "transcripts/full_transcript.srt"  # your SRT or TXT file
    output_file = "summary/final_summary.txt"
    
    summarizer.summarize_file(input_file, output_file, super_summary=True)
