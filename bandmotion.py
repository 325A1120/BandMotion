
# 安定版のStreamlitとMediaPipeをインストール
!pip install -q transformers torch

!pip install -U streamlit mediapipe opencv-python matplotlib

# localtunnelの確認
!npm install -g localtunnel

"""**Streamlitアプリのコード**"""

# Commented out IPython magic to ensure Python compatibility.
# %%writefile app.py
# import os
# import tempfile
# import urllib.request
# from collections import deque
# import base64
# import streamlit as st
# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
# from PIL import Image
# import mediapipe as mp
# from mediapipe.tasks import python
# from mediapipe.tasks.python import vision
# import torch
# from transformers import CLIPProcessor, CLIPModel
# 
# st.title("🎸 BandMotion - 演奏フォームアナライザー")
# st.write("バンド演奏の【画像】または【動画】をアップロードして、骨格（Pose）や手の動きを検出・分析します。")
# 
# # 1. 骨格検出モデルのダウンロード
# POSE_MODEL_PATH = "pose_landmarker_full.task"
# if not os.path.exists(POSE_MODEL_PATH):
#     with st.spinner("高精度な骨格検出モデルをダウンロード中..."):
#         url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task"
#         urllib.request.urlretrieve(url, POSE_MODEL_PATH)
# 
# # 2. 演奏シーン・パート判定AI（CLIP）の読み込み
# @st.cache_resource
# def load_clip_model():
#     model_name = "openai/clip-vit-base-patch32"
#     model = CLIPModel.from_pretrained(model_name)
#     processor = CLIPProcessor.from_pretrained(model_name)
#     return model, processor
# 
# clip_model, clip_processor = load_clip_model()
# 
# POSE_CONNECTIONS = [
#     (11, 12), (11, 23), (12, 24), (23, 24),
#     (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
#     (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
#     (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
#     (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
#     (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10)
# ]
# 
# PART_ROLES = {
#     "guitar": {
#         "title": "🎸 ギター（Guitar）",
#         "role": "メロディやコード（和音）を奏で、楽曲の華やかさや感情表現をリードする花形パートです。リフやソロでバンドの個性を印象づけます。",
#         "songs": [
#             ("天体観測 / BUMP OF CHICKEN", "イントロの疾走感あふれるギターリフと、2本のギターの掛け合いが象徴的な定番ロック曲。"),
#             ("世界が終るまでは… / WANDS", "哀愁漂うメロディラインと、感情のこもったエモーショナルなギターソロが光る名曲。"),
#             ("シルエット / KANA-BOON", "軽快なカッティングとキャッチーなリフでライブでも盛り上がる疾走感抜群のナンバー。")
#         ]
#     },
#     "bass": {
#         "title": "🎸 ベース（Bass）",
#         "role": "低音域を支え、ドラムと連携してリズムとコード感をつなぐバンドの土台（リズム隊）です。楽曲全体のグルーヴと安定感を生み出します。",
#         "songs": [
#             ("白日 / King Gnu", "繊細な指弾きからサビの力強いグルーヴまで、ベースの存在感が際立つ名曲。"),
#             ("怪獣の花唄 / Vaundy", "疾走感のあるルート弾きと跳ねるリズムで、バンド全体の勢いを牽引する人気曲。"),
#             ("高嶺の花子さん / back number", "サビで大きく動くメロディアスなベースラインが楽曲の疾走感を支える人気ロック曲。")
#         ]
#     },
#     "drums": {
#         "title": "🥁 ドラム（Drums）",
#         "role": "楽曲のテンポとリズムを司るバンドの心臓部です。手足を使ったダイナミックな演奏で、バンド全体の勢いや緩急をコントロールします。",
#         "songs": [
#             ("インフェルノ / Mrs. GREEN APPLE", "高速テンポと手数の多いフィルインが続く、エネルギッシュなドラムが主役の楽曲。"),
#             ("ミックスナッツ / Official髭男dism", "ジャズ調の跳ねるリズムと超高速フィルインが炸裂する、テクニックと疾走感満載の人気曲。"),
#             ("飛行艇 / King Gnu", "重厚で地響きのようなビートとダイナミックなストロークで圧倒的スケール感を生み出す名曲。")
#         ]
#     },
#     "keyboard": {
#         "title": "🎹 キーボード / ピアノ（Keyboard）",
#         "role": "豊かな和音や多彩な音色で楽曲に広がりと彩りを与えるパートです。メロディの補強から空間的な演出まで幅広く支えます。",
#         "songs": [
#             ("マリーゴールド / あいみょん", "温かみのあるコードバッキングとサビを彩るストリングス・ピアノの音色が心地よい人気曲。"),
#             ("キセキ / GReeeeN", "印象的なピアノのイントロと優しい和音で楽曲全体の感動を引き立てる定番名曲。"),
#             ("115万キロのフィルム / Official髭男dism", "軽快でリズミカルなピアノ伴奏と美しいコード展開が主役として輝く人気ナンバー。")
#         ]
#     },
#     "vocal": {
#         "title": "🎤 ボーカル（Vocal）",
#         "role": "歌詞とメロディを直接届け、バンドの顔として観客や聴き手の感情を引き込むフロントマンです。",
#         "songs": [
#             ("水平線 / back number", "優しく寄り添うような歌い出しからサビの力強い感情表現まで、歌詞が心に響く名バラード。"),
#             ("Pretender / Official髭男dism", "伸びやかなハイトーンと繊細な表現力で、切ないメロディを歌い上げる大ヒット曲。"),
#             ("KICK BACK / 米津玄師", "疾走感あふれるビートに乗せたエッジの効いた歌唱と圧倒的エネルギーが魅力の人気曲。")
#         ]
#     }
# }
# 
# def check_playing_scene(pil_img):
#     labels = [
#         "a photo of a musician playing an instrument or singing passionately on stage",
#         "a person doing everyday normal activities, sitting, working, or eating",
#         "a person just standing, walking, or posing for a photo without instruments",
#         "a person doing sports, dancing, or exercising",
#         "a landscape, building, animal, or object without people"
#     ]
#     inputs = clip_processor(text=labels, images=pil_img, return_tensors="pt", padding=True)
#     with torch.no_grad():
#         outputs = clip_model(**inputs)
#         probs = outputs.logits_per_image.softmax(dim=1)[0]
#     return probs[0].item()
# 
# def detect_and_show_part(pil_img):
#     part_keys = ["guitar", "bass", "drums", "keyboard", "vocal", "none"]
#     # ★エレキギターとベースを明確に区別するための専用プロンプト
#     part_prompts = [
#         "a lead guitarist playing a 6-string electric guitar with a short neck, thin strings, and a guitar pick",
#         "a bass player plucking 4 very thick strings on a long-neck electric bass instrument",
#         "a drummer playing a drum set with drumsticks and cymbals",
#         "a keyboardist playing a piano or synthesizer keyboard",
#         "a singer singing into a microphone without holding a guitar",
#         "a person doing everyday non-musical activities, sitting at a desk, eating, or just standing"
#     ]
#     part_inputs = clip_processor(text=part_prompts, images=pil_img, return_tensors="pt", padding=True)
#     with torch.no_grad():
#         part_outputs = clip_model(**part_inputs)
#         part_probs = part_outputs.logits_per_image.softmax(dim=1)[0]
# 
#     best_idx = torch.argmax(part_probs).item()
#     detected_part = part_keys[best_idx]
#     part_confidence = part_probs[best_idx].item()
# 
#     st.divider()
#     if detected_part == "none":
#         st.warning(f"⚠️ 楽器の演奏や歌唱の動作を明確に特定できませんでした。（確信度: {part_confidence*100:.1f}%）\n\n音楽と無関係な画像の可能性があります。")
#         return
# 
#     role_info = PART_ROLES[detected_part]
#     st.subheader("🎵 検出されたパートとバンド内の役割")
#     st.info(f"**判定パート：{role_info['title']}**（確信度: {part_confidence*100:.1f}%）\n\n{role_info['role']}")
# 
#     st.subheader("🔥 このパートが活躍する代表曲・人気曲")
#     for song_title, song_desc in role_info["songs"]:
#         st.markdown(f"- **🎶 {song_title}**：{song_desc}")
#     st.caption("※著作権に配慮し、音源の再生は行わず曲名と演奏の特徴のみを表示しています。")
# 
# def draw_skeleton_on_frame(rgb_frame, pose_detector, timestamp_ms=None, last_points=None, left_trail=None, right_trail=None):
#     h, w, _ = rgb_frame.shape
#     mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
#     if timestamp_ms is not None:
#         pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)
#     else:
#         pose_result = pose_detector.detect(mp_image)
# 
#     annotated = rgb_frame.copy()
#     detected = False
#     current_points = None
# 
#     if pose_result.pose_landmarks:
#         detected = True
#         landmarks = pose_result.pose_landmarks[0]
#         current_points = {}
#         for idx, lm in enumerate(landmarks):
#             cx, cy = int(lm.x * w), int(lm.y * h)
#             if last_points and idx in last_points:
#                 px, py = last_points[idx]
#                 cx = int(0.7 * cx + 0.3 * px)
#                 cy = int(0.7 * cy + 0.3 * py)
#             current_points[idx] = (cx, cy)
#     elif last_points is not None:
#         current_points = last_points
# 
#     if current_points:
#         if left_trail is not None and 15 in current_points:
#             left_trail.append(current_points[15])
#             pts = list(left_trail)
#             for i in range(1, len(pts)):
#                 thickness = max(2, int((i / len(pts)) * 7))
#                 cv2.line(annotated, pts[i - 1], pts[i], (0, 220, 255), thickness)
# 
#         if right_trail is not None and 16 in current_points:
#             right_trail.append(current_points[16])
#             pts = list(right_trail)
#             for i in range(1, len(pts)):
#                 thickness = max(2, int((i / len(pts)) * 7))
#                 cv2.line(annotated, pts[i - 1], pts[i], (255, 165, 0), thickness)
# 
#         for start_idx, end_idx in POSE_CONNECTIONS:
#             if start_idx in current_points and end_idx in current_points:
#                 cv2.line(annotated, current_points[start_idx], current_points[end_idx], (0, 255, 128), 3)
#         for idx, (cx, cy) in current_points.items():
#             radius = 7 if idx in (15, 16) else 5
#             color = (0, 220, 255) if idx == 15 else ((255, 165, 0) if idx == 16 else (255, 50, 50))
#             cv2.circle(annotated, (cx, cy), radius, color, -1)
#             cv2.circle(annotated, (cx, cy), 2, (255, 255, 255), -1)
# 
#     return annotated, detected, current_points
# 
# # --- メイン処理 ---
# uploaded_file = st.file_uploader(
#     "演奏中の画像（JPG/PNG）または動画（MP4/MOV）を選択してください",
#     type=["jpg", "jpeg", "png", "mp4", "mov"]
# )
# 
# if uploaded_file is not None:
#     file_ext = uploaded_file.name.split(".")[-1].lower()
# 
#     if file_ext in ["jpg", "jpeg", "png"]:
#         image = Image.open(uploaded_file).convert("RGB")
#         img_array = np.array(image)
# 
#         col1, col2 = st.columns(2)
#         with col1:
#             st.subheader("元画像")
#             st.image(image, width="stretch")
# 
#         playing_prob = check_playing_scene(image)
#         if playing_prob < 0.70:
#             with col2:
#                 st.subheader("判定結果")
#                 st.warning("⚠️ 演奏中の画像をアップロードしてください。")
#                 st.caption(f"（演奏シーン判定スコア: {playing_prob*100:.1f}%）")
#             st.stop()
# 
#         pose_options = vision.PoseLandmarkerOptions(
#             base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
#             min_pose_detection_confidence=0.25,
#             min_pose_presence_confidence=0.25,
#             output_segmentation_masks=False
#         )
#         pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
#         annotated_image, detected, _ = draw_skeleton_on_frame(img_array, pose_detector)
# 
#         if detected:
#             with col2:
#                 st.subheader("骨格検出結果")
#                 st.image(annotated_image, width="stretch")
#             st.success(f"演奏シーンを確認し、骨格の検出が完了しました！（演奏度: {playing_prob*100:.1f}%）")
#             detect_and_show_part(image)
#         else:
#             with col2:
#                 st.subheader("骨格検出結果")
#                 st.warning("人物の骨格が検出できませんでした。別の画像を試してください。")
# 
#     elif file_ext in ["mp4", "mov"]:
#         tfile = tempfile.NamedTemporaryFile(delete=False, suffix=f".{file_ext}")
#         tfile.write(uploaded_file.read())
#         video_path = tfile.name
# 
#         cap = cv2.VideoCapture(video_path)
#         total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#         fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
#         width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
#         height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
# 
#         mid_frame_idx = max(0, total_frames // 2)
#         cap.set(cv2.CAP_PROP_POS_FRAMES, mid_frame_idx)
#         ret, mid_frame = cap.read()
# 
#         if not ret:
#             st.error("動画の読み込みに失敗しました。")
#         else:
#             mid_rgb = cv2.cvtColor(mid_frame, cv2.COLOR_BGR2RGB)
#             mid_pil = Image.fromarray(mid_rgb)
#             playing_prob = check_playing_scene(mid_pil)
# 
#             col1, col2 = st.columns(2)
#             with col1:
#                 st.subheader("元動画")
#                 st.video(video_path)
# 
#             if playing_prob < 0.70:
#                 with col2:
#                     st.subheader("判定結果")
#                     st.warning("⚠️ 演奏中の動画をアップロードしてください。")
#                     st.caption(f"（演奏シーン判定スコア: {playing_prob*100:.1f}%）")
#                 st.stop()
# 
#             with col2:
#                 st.subheader("骨格＆手の軌跡検出（解析中...）")
#                 progress_bar = st.progress(0)
#                 status_text = st.empty()
# 
#             out_raw = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
#             out_web = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4").name
#             fourcc = cv2.VideoWriter_fourcc(*"mp4v")
#             out = cv2.VideoWriter(out_raw, fourcc, fps, (width, height))
# 
#             pose_options = vision.PoseLandmarkerOptions(
#                 base_options=python.BaseOptions(model_asset_path=POSE_MODEL_PATH),
#                 running_mode=vision.RunningMode.VIDEO,
#                 min_pose_detection_confidence=0.2,
#                 min_pose_presence_confidence=0.2,
#                 min_tracking_confidence=0.2,
#                 output_segmentation_masks=False
#             )
#             pose_detector = vision.PoseLandmarker.create_from_options(pose_options)
# 
#             cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
#             frame_count = 0
#             detected_frames = 0
#             last_points = None
#             miss_count = 0
# 
#             left_trail = deque(maxlen=15)
#             right_trail = deque(maxlen=15)
#             times_sec = []
#             left_speeds = []
#             right_speeds = []
#             prev_left = None
#             prev_right = None
#             diag = np.hypot(width, height)
# 
#             while True:
#                 ret, frame = cap.read()
#                 if not ret:
#                     break
#                 rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#                 timestamp_ms = int((frame_count / fps) * 1000)
#                 annotated_rgb, detected, current_points = draw_skeleton_on_frame(
#                     rgb, pose_detector, timestamp_ms=timestamp_ms,
#                     last_points=last_points, left_trail=left_trail, right_trail=right_trail
#                 )
# 
#                 l_spd, r_spd = 0.0, 0.0
#                 if current_points:
#                     if 15 in current_points:
#                         if prev_left is not None:
#                             dist = np.hypot(current_points[15][0] - prev_left[0], current_points[15][1] - prev_left[1])
#                             l_spd = (dist / diag) * fps * 100
#                         prev_left = current_points[15]
#                     if 16 in current_points:
#                         if prev_right is not None:
#                             dist = np.hypot(current_points[16][0] - prev_right[0], current_points[16][1] - prev_right[1])
#                             r_spd = (dist / diag) * fps * 100
#                         prev_right = current_points[16]
# 
#                 times_sec.append(frame_count / fps)
#                 left_speeds.append(l_spd)
#                 right_speeds.append(r_spd)
# 
#                 if detected:
#                     detected_frames += 1
#                     last_points = current_points
#                     miss_count = 0
#                 else:
#                     miss_count += 1
#                     if miss_count > 5:
#                         last_points = None
#                         left_trail.clear()
#                         right_trail.clear()
# 
#                 annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
#                 out.write(annotated_bgr)
#                 frame_count += 1
#                 if total_frames > 0 and frame_count % 5 == 0:
#                     progress_bar.progress(min(frame_count / total_frames, 1.0))
#                     status_text.text(f"フレーム解析中: {frame_count} / {total_frames}")
# 
#             cap.release()
#             out.release()
#             progress_bar.progress(1.0)
#             status_text.text("ブラウザ再生用に最適化中...")
# 
#             os.system(f"ffmpeg -y -i {out_raw} -vf \"scale='min(640,iw)':-2\" -r {fps} -vcodec libx264 -pix_fmt yuv420p -crf 28 -preset veryfast -movflags +faststart {out_web} -loglevel quiet")
#             final_video = out_web if os.path.exists(out_web) and os.path.getsize(out_web) > 0 else out_raw
# 
#             status_text.empty()
#             progress_bar.empty()
# 
#             with open(final_video, "rb") as f:
#                 video_bytes = f.read()
#             b64_video = base64.b64encode(video_bytes).decode("utf-8")
# 
#             with col2:
#                 st.subheader("骨格＆手の軌跡検出結果")
#                 st.markdown(
#                     f'<video width="100%" controls autoplay loop muted playsinline>'
#                     f'<source src="data:video/mp4;base64,{b64_video}" type="video/mp4">'
#                     f'</video>',
#                     unsafe_allow_html=True
#                 )
#                 st.caption("🔵 水色の線：左手の軌跡 ／ 🟠 オレンジの線：右手の軌跡")
# 
#             detect_rate = (detected_frames / max(1, frame_count)) * 100
#             st.success(f"動画の骨格・手の動き解析が完了しました！（演奏度: {playing_prob*100:.1f}% / 骨格検出率: {detect_rate:.1f}%）")
# 
#             st.divider()
#             st.subheader("📈 手の動きのスピード推移（モーション分析）")
#             mcol1, mcol2, mcol3 = st.columns(3)
#             avg_l = np.mean(left_speeds) if left_speeds else 0
#             avg_r = np.mean(right_speeds) if right_speeds else 0
#             max_spd = max(max(left_speeds, default=0), max(right_speeds, default=0))
#             mcol1.metric("左手 平均スピード", f"{avg_l:.1f}")
#             mcol2.metric("右手 平均スピード", f"{avg_r:.1f}")
#             mcol3.metric("最高スピード（ピーク）", f"{max_spd:.1f}")
# 
#             fig, ax = plt.subplots(figsize=(8, 3))
#             ax.plot(times_sec, left_speeds, label="Left Hand (Cyan)", color="#00B4D8", linewidth=2)
#             ax.plot(times_sec, right_speeds, label="Right Hand (Orange)", color="#FF8C00", linewidth=2)
#             ax.set_xlabel("Time (sec)")
#             ax.set_ylabel("Hand Speed Index")
#             ax.set_title("Hand Movement Speed Over Time")
#             ax.grid(True, linestyle="--", alpha=0.5)
#             ax.legend(loc="upper right")
#             fig.tight_layout()
#             st.pyplot(fig)
# 
#             detect_and_show_part(mid_pil)

"""Streamlitの起動"""

# Cloudflare Tunnel をダウンロード（数秒で終わります）
!wget -q -nc https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
!chmod +x cloudflared-linux-amd64

# Streamlitとトンネルを起動
!streamlit run app.py & ./cloudflared-linux-amd64 tunnel --url http://localhost:8501
