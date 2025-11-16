import runpod
import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier
import base64
import io

# Load model once when container starts
print("Loading SpeechBrain ECAPA-TDNN model...")
classifier = EncoderClassifier.from_hparams(
    source="speechbrain/spkrec-ecapa-voxceleb",
    savedir="pretrained_models/spkrec-ecapa-voxceleb"
)
print("Model loaded successfully!")

def handler(job):
    """
    Extract 192-dimensional speaker embedding from audio.
    
    Input: {"audio_base64": "base64_encoded_audio"}
    Output: {"embedding": [192 floats], "shape": [1, 1, 192]}
    """
    try:
        job_input = job["input"]
        audio_base64 = job_input.get("audio_base64")
        
        if not audio_base64:
            return {"error": "No audio_base64 provided"}
        
        # Decode base64 to audio
        audio_bytes = base64.b64decode(audio_base64)
        audio_buffer = io.BytesIO(audio_bytes)
        signal, sample_rate = torchaudio.load(audio_buffer)
        
        # Resample to 16kHz if needed
        if sample_rate != 16000:
            resampler = torchaudio.transforms.Resample(sample_rate, 16000)
            signal = resampler(signal)
        
        # Convert to mono if stereo
        if signal.shape[0] > 1:
            signal = torch.mean(signal, dim=0, keepdim=True)
        
        # Extract 192-dim embedding
        embeddings = classifier.encode_batch(signal)
        embedding_list = embeddings.squeeze().cpu().numpy().tolist()
        
        return {
            "embedding": embedding_list,
            "shape": list(embeddings.shape)
        }
        
    except Exception as e:
        return {"error": str(e)}

if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
