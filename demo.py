"""
Gradio Demo Application for Vietnamese Sign Language Recognition
Fixed to work with lstm_attention.py structure
"""

import os
import torch
import numpy as np
import cv2
import json
import logging
from pathlib import Path
from typing import Dict, Tuple, Optional
import gradio as gr
from datetime import datetime

from utils.config import VSLConfig
from utils.dataset import MediaPipeExtractor
from models.lstm_attention import create_model  # ✅ Use factory function

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VSLDemoApp:
    """
    Gradio demo application for VSL recognition
    Supports video upload and webcam recording
    """
    
    def __init__(self, 
                 checkpoint_path: str,
                 label_map_path: str,
                 config: VSLConfig = None):
        """
        Initialize demo application
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            label_map_path: Path to label mapping JSON
            config: VSL configuration (optional)
        """
        self.config = config or VSLConfig()
        self.device = torch.device(self.config.device)
        
        # Load label mapping
        with open(label_map_path, 'r', encoding='utf-8') as f:
            self.label_map = json.load(f)
        self.idx_to_label = {v: k for k, v in self.label_map.items()}
        
        logger.info(f"Loaded {len(self.label_map)} sign language classes")
        
        # Initialize MediaPipe extractor
        self.extractor = MediaPipeExtractor(self.config)
        
        # Load model
        self.model = self._load_model(checkpoint_path)
        logger.info("Model loaded successfully for demo")
        
        # Store prediction history
        self.prediction_history = []
    
    def _load_model(self, checkpoint_path: str) -> torch.nn.Module:
        """Load trained model from checkpoint"""
        model = create_model(self.config).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=False
        )
        
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        logger.info(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
        
        return model
    
    def extract_keypoints(self, video_path: str) -> Optional[np.ndarray]:
        """
        Extract keypoints from video
        
        Args:
            video_path: Path to video file
            
        Returns:
            Keypoints array or None if extraction fails
        """
        try:
            logger.info(f"Extracting keypoints from: {video_path}")
            sequence = self.extractor.process_video(
                video_path,
                target_frames=self.config.model.sequence_length
            )
                        
            if sequence is not None:
                logger.info(f"Successfully extracted keypoints: {sequence.shape}")
            else:
                logger.error("Keypoint extraction returned None")
                
            return sequence
        except Exception as e:
            logger.error(f"Error extracting keypoints: {str(e)}", exc_info=True)
            return None
    
    @torch.no_grad()
    def predict(self, keypoints: np.ndarray) -> Dict:
        """
        Predict sign language label from keypoints
        
        Args:
            keypoints: Keypoints array of shape (sequence_length, num_keypoints, 3)
            
        Returns:
            Dictionary containing prediction results
        """
        # Convert to tensor and add batch dimension
        keypoints_tensor = torch.from_numpy(keypoints).float().unsqueeze(0).to(self.device)
        
        # Create attention mask (all frames are valid)
        mask = torch.ones(1, keypoints_tensor.shape[1], dtype=torch.bool).to(self.device)
        
        # Forward pass
        outputs = self.model(keypoints_tensor, mask)
        logits = outputs['logits']
        
        # Get prediction and confidence
        probs = torch.softmax(logits, dim=-1)
        confidence, pred_idx = probs.max(dim=-1)
        
        pred_idx = pred_idx.item()
        confidence = confidence.item()
        
        # Get top-5 predictions
        top5_probs, top5_indices = probs.topk(5, dim=-1)
        top5_probs = top5_probs.squeeze().cpu().numpy()
        top5_indices = top5_indices.squeeze().cpu().numpy()
        
        top5_predictions = [
            {
                'word': self.idx_to_label.get(idx, f"Unknown_{idx}"),
                'confidence': float(prob)
            }
            for idx, prob in zip(top5_indices, top5_probs)
        ]
        
        print(top5_predictions)
        
        return {
            'predicted_label': pred_idx,
            'predicted_word': self.idx_to_label.get(pred_idx, f"Unknown_{pred_idx}"),
            'confidence': confidence,
            'top5_predictions': top5_predictions,
        }
    
    def process_video(self, video_path: str) -> Tuple[str, Dict, str]:
        """
        Process video and return predictions
        
        Args:
            video_path: Path to video file
            
        Returns:
            Tuple of (result text, top5 dict, status message)
        """
        if video_path is None:
            return "⚠️ Vui lòng tải lên video", {}, "Chưa có video"
        
        try:
            logger.info(f"Processing video: {video_path}")
            
            # Check if file exists
            if not os.path.exists(video_path):
                return f"❌ File không tồn tại: {video_path}", {}, "Lỗi file"
            
            # Extract keypoints
            keypoints = self.extract_keypoints(video_path)
            
            if keypoints is None:
                return """❌ Không thể trích xuất keypoints từ video. 

**Gợi ý:**
- Đảm bảo video rõ ràng và ánh sáng tốt
- Video nên có người thực hiện ký hiệu
- Định dạng video hợp lệ (.mp4, .avi, .mov)
- Thời lượng 2-5 giây""", {}, "Lỗi xử lý"
            
            # Predict
            logger.info("Running prediction...")
            prediction = self.predict(keypoints)
            
            # Store in history
            self.prediction_history.append({
                'timestamp': datetime.now().isoformat(),
                'video_path': video_path,
                'prediction': prediction
            })
            
            # Format main result
            main_result = f"""
            # 🎯 Kết quả nhận diện

            ## Từ dự đoán: **{prediction['predicted_word']}**
            ### Độ tin cậy: **{prediction['confidence']:.2f}**


            """
            
            # Format top-5 predictions for JSON display
            top5_dict = {
                f"#{i+1} - {pred['word']}": f"{pred['confidence']:.2f}"
                for i, pred in enumerate(prediction['top5_predictions'], 1)
            }
            
            # Status message
            status = f"✅ Thành công - Dự đoán: {prediction['predicted_word']}"
            
            logger.info(f"Prediction successful: {prediction['predicted_word']} ({prediction['confidence']:.2%})")
            
            return main_result, top5_dict, status
            
        except Exception as e:
            logger.error(f"Error processing video: {str(e)}", exc_info=True)
            error_msg = f"""
❌ **Lỗi xử lý video**

**Chi tiết lỗi:** {str(e)}

**Gợi ý:**
- Đảm bảo video có định dạng hợp lệ (.mp4, .avi, .mov)
- Video nên rõ ràng, ánh sáng tốt
- Chỉ nên có một người trong video
- Thời lượng video 2-5 giây
- Kiểm tra model đã train đúng không
"""
            return error_msg, {}, f"Lỗi: {str(e)}"
    
    def process_webcam(self, video_path: str) -> Tuple[str, Dict, str]:
        """
        Process webcam recording (same as video upload)
        
        Args:
            video_path: Path to recorded video
            
        Returns:
            Tuple of (result text, top5 dict, status message)
        """
        return self.process_video(video_path)
    
    def get_example_video_info(self, video_path: str) -> str:
        """Get information about example video"""
        if video_path is None:
            return "Chọn một video mẫu để xem thông tin"
        
        try:
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps if fps > 0 else 0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            
            return f"""
📹 **Thông tin video mẫu:**
- Độ phân giải: {width}x{height}
- FPS: {fps:.2f}
- Số frames: {frame_count}
- Thời lượng: {duration:.2f}s
"""
        except Exception as e:
            return f"Không thể đọc thông tin video: {str(e)}"
    
    def get_statistics(self) -> str:
        """Get prediction statistics"""
        if not self.prediction_history:
            return "Chưa có dự đoán nào"
        
        total = len(self.prediction_history)
        avg_confidence = np.mean([p['prediction']['confidence'] for p in self.prediction_history])
        
        from collections import Counter
        word_counts = Counter([p['prediction']['predicted_word'] for p in self.prediction_history])
        most_common = word_counts.most_common(3)
        
        stats = f"""
📈 **Thống kê sử dụng:**
- Tổng số dự đoán: {total}
- Độ tin cậy trung bình: {avg_confidence:.2%}

**Top 3 từ được dự đoán:**
"""
        for word, count in most_common:
            stats += f"\n- {word}: {count} lần"
        
        return stats
    
    def clear_history(self) -> str:
        """Clear prediction history"""
        self.prediction_history = []
        return "✅ Đã xóa lịch sử dự đoán"


def create_demo_interface(app: VSLDemoApp, example_videos: list = None):
    """
    Create Gradio interface
    
    Args:
        app: VSLDemoApp instance
        example_videos: List of example video paths
    """
    
    # Custom CSS
    custom_css = """
    .gradio-container {
        font-family: 'Arial', sans-serif;
    }
    .main-header {
        text-align: center;
        padding: 20px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    """
    
    with gr.Blocks(css=custom_css, title="VSL Recognition Demo") as demo:
        
        # Header
        gr.HTML("""
        <div class="main-header">
            <h1>🤟 Vietnamese Sign Language Recognition</h1>
            <p>Hệ thống nhận diện ngôn ngữ ký hiệu Việt Nam</p>
            <p><i>Powered by PyTorch + MediaPipe</i></p>
        </div>
        """)
        
        gr.Markdown("""
        ## 📖 Hướng dẫn sử dụng:
        1. **Tải video lên** hoặc **Quay video** từ webcam
        2. Nhấn **"Nhận diện"** để xử lý
        3. Xem kết quả dự đoán và top-5 từ gần nhất
        
        **Lưu ý:** Video nên rõ ràng, ánh sáng tốt, và chỉ chứa một người thực hiện ký hiệu.
        """)
        
        # Main tabs
        with gr.Tabs():
            
            # Tab 1: Video Upload
            with gr.TabItem("📤 Tải video lên"):
                with gr.Row():
                    with gr.Column(scale=1):
                        video_input = gr.Video(
                            label="Tải video lên (.mp4, .avi, .mov)",
                            sources=["upload"]
                        )
                        
                        process_btn = gr.Button(
                            "🎯 Nhận diện ngôn ngữ ký hiệu",
                            variant="primary",
                            size="lg"
                        )
                        
                        if example_videos:
                            gr.Markdown("### 📁 Video mẫu:")
                            example_dropdown = gr.Dropdown(
                                choices=example_videos,
                                label="Chọn video mẫu",
                                interactive=True
                            )
                            load_example_btn = gr.Button("📥 Load video mẫu")
                            example_info = gr.Markdown("Chọn một video mẫu...")
                    
                    with gr.Column(scale=1):
                        result_output = gr.Markdown(
                            label="Kết quả nhận diện",
                            value="Chờ xử lý..."
                        )
                        
                        top5_output = gr.JSON(
                            label="🏆 Top-5 dự đoán",
                            value={}
                        )
                        
                        status_output = gr.Textbox(
                            label="Trạng thái",
                            value="Sẵn sàng",
                            interactive=False
                        )
            
            # Tab 2: Webcam
            with gr.TabItem("📹 Quay từ Webcam"):
                with gr.Row():
                    with gr.Column(scale=1):
                        webcam_input = gr.Video(
                            label="Quay video từ webcam",
                            sources=["webcam"]
                        )
                        
                        webcam_process_btn = gr.Button(
                            "🎯 Nhận diện từ webcam",
                            variant="primary",
                            size="lg"
                        )
                        
                        gr.Markdown("""
                        ### 💡 Tips khi quay:
                        - Đảm bảo ánh sáng đủ sáng
                        - Đặt camera sao cho thấy rõ toàn thân phía trên
                        - Thực hiện ký hiệu rõ ràng, không quá nhanh
                        - Thời gian quay khoảng 2-5 giây
                        """)
                    
                    with gr.Column(scale=1):
                        webcam_result_output = gr.Markdown(
                            label="Kết quả nhận diện",
                            value="Chờ xử lý..."
                        )
                        
                        webcam_top5_output = gr.JSON(
                            label="🏆 Top-5 dự đoán",
                            value={}
                        )
                        
                        webcam_status_output = gr.Textbox(
                            label="Trạng thái",
                            value="Sẵn sàng",
                            interactive=False
                        )
            
            # Tab 3: Statistics
            with gr.TabItem("📊 Thống kê & Thông tin"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 📈 Thống kê sử dụng")
                        stats_output = gr.Markdown("Chưa có dữ liệu")
                        
                        with gr.Row():
                            refresh_stats_btn = gr.Button("🔄 Cập nhật thống kê")
                            clear_history_btn = gr.Button("🗑️ Xóa lịch sử", variant="stop")
                        
                        clear_status = gr.Textbox(label="Trạng thái", interactive=False)
                    
                    with gr.Column():
                        gr.Markdown(f"""
                        ### ℹ️ Thông tin hệ thống
                        
                        **Mô hình:**
                        - Architecture: {app.config.model.model_type}
                        - Số lớp: {len(app.label_map)} từ/cụm từ
                        - Device: {app.device}
                        
                        **Cấu hình:**
                        - Sequence length: {app.config.model.sequence_length} frames
                        
                        **Keypoints:**
                        - Pose: 33 điểm
                        - Left Hand: 21 điểm
                        - Right Hand: 21 điểm
                        - **Tổng: 543 keypoints × 3 coords (x,y,z)**
                        
                        ---
                        
                        **🎓 Project VSL Learning - Sudo Code 2025**
                        """)
        
        # Event handlers
        process_btn.click(
            fn=app.process_video,
            inputs=[video_input],
            outputs=[result_output, top5_output, status_output]
        )
        
        webcam_process_btn.click(
            fn=app.process_webcam,
            inputs=[webcam_input],
            outputs=[webcam_result_output, webcam_top5_output, webcam_status_output]
        )
        
        if example_videos:
            load_example_btn.click(
                fn=lambda x: x,
                inputs=[example_dropdown],
                outputs=[video_input]
            )
            
            example_dropdown.change(
                fn=app.get_example_video_info,
                inputs=[example_dropdown],
                outputs=[example_info]
            )
        
        refresh_stats_btn.click(
            fn=app.get_statistics,
            outputs=[stats_output]
        )
        
        clear_history_btn.click(
            fn=app.clear_history,
            outputs=[clear_status]
        )
        
        gr.Markdown("""
        ---
        <div style="text-align: center; color: #666;">
            <p>© 2025 Project VSL Learning | Built with Gradio, PyTorch & MediaPipe</p>
            <p><i>Hỗ trợ người khiếm thính học ngôn ngữ ký hiệu Việt Nam</i></p>
        </div>
        """)
    
    return demo


"""Main function to launch demo"""

# Create demo app
logger.info("Initializing VSL Demo Application...")
app = VSLDemoApp(
    checkpoint_path="checkpoints/best_model.pth",
    label_map_path="data/label_map.json",
)

# Create interface
logger.info("Creating Gradio interface...")
demo = create_demo_interface(app, example_videos=None)


if __name__ == "__main__":
    demo.launch()