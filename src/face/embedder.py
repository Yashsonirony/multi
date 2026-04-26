import numpy as np
import torch
from facenet_pytorch import InceptionResnetV1


class FaceNetEmbedder:
    """FaceNet embedding extractor running on CPU by default."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.model = InceptionResnetV1(pretrained="vggface2").eval().to(self.device)

    def _to_tensor(self, rgb_face_160: np.ndarray) -> torch.Tensor:
        x = rgb_face_160.astype(np.float32) / 255.0
        x = (x - 0.5) / 0.5  # map [0,1] -> [-1,1]
        x = np.transpose(x, (2, 0, 1))
        t = torch.from_numpy(x).unsqueeze(0).to(self.device)
        return t

    @torch.no_grad()
    def embed(self, rgb_face_160: np.ndarray) -> np.ndarray:
        tensor = self._to_tensor(rgb_face_160)
        emb = self.model(tensor).cpu().numpy()[0]
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        return emb.astype(np.float32)

