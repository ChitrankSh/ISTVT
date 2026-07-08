import math
import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt

class LRPVisualizer:
    """
    Implements class-discriminative heatmap generation for ISTVT.
    """
    def __init__(self, model, device="cpu"):
        self.model = model
        self.device = device
        self.model.eval()

    def generate_heatmaps(self, video_tensor):
        video_tensor = video_tensor.to(self.device).requires_grad_(True)
        logits = self.model(video_tensor)
        prob = torch.sigmoid(logits)
        
        target_score = logits[0, 0]
        self.model.zero_grad()
        target_score.backward(retain_graph=True)
        
        T_plus_1 = self.model.sequence_length + 1
        HW_plus_1 = self.model.num_patches + 1
        
        U_t = torch.eye(T_plus_1, device=self.device).unsqueeze(0).repeat(HW_plus_1, 1, 1)
        U_s = torch.eye(HW_plus_1, device=self.device).unsqueeze(0).repeat(T_plus_1, 1, 1)
        
        for block in self.model.blocks:
            attn_layer = block.attn
            A_t = attn_layer.saved_attn_temp
            grad_A_t = A_t.grad if A_t.grad is not None else torch.zeros_like(A_t)
            
            A_s = attn_layer.saved_attn_spat
            grad_A_s = A_s.grad if A_s.grad is not None else torch.zeros_like(A_s)
            
            rel_t = (A_t * grad_A_t).mean(dim=2).squeeze(0)
            A_bar_t = torch.eye(T_plus_1, device=self.device).unsqueeze(0) + rel_t.clamp(min=0)
            
            rel_s = (A_s * grad_A_s).mean(dim=2).squeeze(0)
            A_bar_s = torch.eye(HW_plus_1, device=self.device).unsqueeze(0) + rel_s.clamp(min=0)
            
            U_t = torch.matmul(U_t, A_bar_t)
            U_s = torch.matmul(U_s, A_bar_s)

        U_t_final = U_t[1:, 0, 1:]
        U_s_final = U_s[1:, 0, 1:]
        
        H_feat = W_feat = int(math.sqrt(self.model.num_patches))
        heatmap_t = U_t_final.t().view(self.model.sequence_length, H_feat, W_feat).detach().cpu().numpy()
        heatmap_s = U_s_final.view(self.model.sequence_length, H_feat, W_feat).detach().cpu().numpy()
        
        upscaled_heatmaps_t = []
        upscaled_heatmaps_s = []
        
        for t in range(self.model.sequence_length):
            h_t = heatmap_t[t]
            h_t = (h_t - h_t.min()) / (h_t.max() - h_t.min() + 1e-8)
            h_t_resized = cv2.resize(h_t, (300, 300), interpolation=cv2.INTER_LINEAR)
            upscaled_heatmaps_t.append(h_t_resized)
            
            h_s = heatmap_s[t]
            h_s = (h_s - h_s.min()) / (h_s.max() - h_s.min() + 1e-8)
            h_s_resized = cv2.resize(h_s, (300, 300), interpolation=cv2.INTER_LINEAR)
            upscaled_heatmaps_s.append(h_s_resized)
            
        return prob.item(), np.stack(upscaled_heatmaps_t), np.stack(upscaled_heatmaps_s)

    def save_visualization(self, frames_tensor, heatmaps_t, heatmaps_s, prediction, save_path="lrp_explanation.png"):
        T = frames_tensor.shape[1]
        fig, axes = plt.subplots(3, T, figsize=(15, 8))
        frames = frames_tensor.squeeze(0).permute(0, 2, 3, 1).cpu().detach().numpy()
        
        for t in range(T):
            img = np.clip(frames[t], 0, 1)
            axes[0, t].imshow(img)
            axes[0, t].axis('off')
            if t == 0:
                axes[0, t].set_ylabel("Original", size='large', labelpad=15)
                
            heatmap_s_colored = cv2.applyColorMap(np.uint8(255 * heatmaps_s[t]), cv2.COLORMAP_JET)
            heatmap_s_colored = (cv2.cvtColor(heatmap_s_colored, cv2.COLOR_BGR2RGB) / 255.0).astype(np.float32)
            overlay_s = cv2.addWeighted(img.astype(np.float32), 0.6, heatmap_s_colored, 0.4, 0)
            axes[1, t].imshow(overlay_s)
            axes[1, t].axis('off')
            if t == 0:
                axes[1, t].set_ylabel("Spatial Focus", size='large', labelpad=15)
                
            heatmap_t_colored = cv2.applyColorMap(np.uint8(255 * heatmaps_t[t]), cv2.COLORMAP_JET)
            heatmap_t_colored = (cv2.cvtColor(heatmap_t_colored, cv2.COLOR_BGR2RGB) / 255.0).astype(np.float32)
            overlay_t = cv2.addWeighted(img.astype(np.float32), 0.6, heatmap_t_colored, 0.4, 0)
            axes[2, t].imshow(overlay_t)
            axes[2, t].axis('off')
            if t == 0:
                axes[2, t].set_ylabel("Temporal Focus", size='large', labelpad=15)
        
        verdict = "FAKE" if prediction > 0.5 else "REAL"
        plt.suptitle(f"ISTVT Deepfake Prediction: {verdict} (Confidence: {prediction*100:.2f}%)", fontsize=16, y=0.98)
        plt.tight_layout()
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[Visualization] Prediction image saved to: {save_path}")