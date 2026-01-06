"""
live_video_rag.py - Real-time video RAG with live camera feed
"""
from __future__ import annotations

import asyncio
import json
import time
import traceback
from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Any

import cv2

import threading

# Import existing functions
from videorag.evidence import (
    Frame,
    build_window_messages,
    build_summary_messages,
    extract_json,
    default_state,
    safe_float,
)
from videorag.openai_api import request_chat
from videorag.util import get_openai_api_key, append_jsonl, write_json, normalize_path
from videorag.paths import make_run_paths
from videorag.entity_vectors import build_entity_vector_index
from videorag.summaries import summarize_captions

# CLIP filtering
try:
    import torch
    import clip
    from PIL import Image
    CLIP_AVAILABLE = True
except ImportError:
    CLIP_AVAILABLE = False

@dataclass(frozen=True)
class LiveVideoRAGConfig:
    fps: float = 1.0 # might want to increase when using CLIP filtering
    window_s: float = 2.0
    stride_s: float = 2.0
    summary_interval_s: float = 10.0
    scale_width: int = 640
    vision_model: str = "gpt-4o-mini"
    summary_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"
    answer_model: str = "gpt-4o-mini"


class LiveVideoRAG:
    def __init__(
        self,
        *,
        config: LiveVideoRAGConfig,
        api_key: str,
        camera_id: int = 0,
        camera_fps: int = 10,  # Camera capture rate (separate from config.fps)
        temp_frame_dir: str | Path = "./temp_frames",
        artifacts_dir: str | Path | None = None,  # If set, save artifacts like original version
    ):
        self.config = config
        self.api_key = api_key
        self.camera_id = camera_id
        self.camera_fps = camera_fps
        self.temp_frame_dir = Path(temp_frame_dir)
        
        # Frame buffer (holds last 30s at camera_fps = 300 frames)
        self.frame_buffer: deque[Frame] = deque(maxlen=int(camera_fps * 30))
        self.frame_count = 0
        self.start_time = None  # Wall clock time when started
        self.video_start_time = 0.0  # Video time (starts at 0)
        self.video_start_wall_time = None  # Wall clock time when video recording started (for accurate timestamps)
        
        # State
        self.state = default_state()
        self.state["next_summary_at_s"] = float(config.summary_interval_s)
        
        # Control
        self.running = False
        self.camera_task: asyncio.Task | None = None
        self.analysis_task: asyncio.Task | None = None
        
        # Thread safety
        # self.state_lock = asyncio.Lock()
        self.state_lock = threading.Lock() 
        
        # Recent windows for query context
        self.recent_windows: deque[dict] = deque(maxlen=50)
        
        # Artifacts (if artifacts_dir is set)
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else None
        if self.artifacts_dir:
            self.paths = make_run_paths(self.artifacts_dir)
            self.paths.run_dir.mkdir(parents=True, exist_ok=True)
            # Initialize evidence.jsonl parent directory
            self.paths.evidence_jsonl.parent.mkdir(parents=True, exist_ok=True)
            self._last_state_save = 0.0
        else:
            self.paths = None
        
        # Create temp directory
        self.temp_frame_dir.mkdir(parents=True, exist_ok=True)

        # Create manifest if artifacts enabled
        if self.paths:
            self._ensure_manifest()

    def _ensure_manifest(self) -> None:
        """Create manifest.json with run configuration (similar to video_rag.py)."""
        manifest = {
            "created_at_unix": int(time.time()),
            "live_video": True,
            "camera_id": self.camera_id,
            "camera_fps": self.camera_fps,
            "fps": self.config.fps,
            "window_s": self.config.window_s,
            "stride_s": self.config.stride_s,
            "summary_interval_s": self.config.summary_interval_s,
            "scale_width": self.config.scale_width,
            "vision_model": self.config.vision_model,
            "summary_model": self.config.summary_model,
            "embedding_model": self.config.embedding_model,
            "answer_model": self.config.answer_model,
        }
        write_json(self.paths.manifest_json, manifest)
        print(f"Artifacts will be saved to: {normalize_path(self.paths.run_dir)}")

    async def start_camera(self) -> None:
        """Continuously capture frames from camera."""
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera {self.camera_id}")
        
        self.start_time = time.time()
        if self.video_start_wall_time is None:
            self.video_start_wall_time = time.time()
        frame_interval = 1.0 / self.camera_fps
        
        print(f"Camera opened successfully, target fps: {self.camera_fps}")  # ADD
        last_frame_time = time.time()  # ADD
        
        try:
            while self.running:
                try:  # ADD inner try/except
                    ret, frame = await asyncio.to_thread(cap.read)
                    
                    now = time.time()  # ADD
                    if now - last_frame_time > 2.0:  # ADD
                        print(f"No frame for {now - last_frame_time:.1f}s")
                    last_frame_time = now  # ADD
                    
                    if not ret:
                        # camera read failed
                        await asyncio.sleep(0.1)
                        continue
                    
                    # Calculate video timestamp (relative to video start) - use wall-clock time for accurate temporal reasoning
                    video_timestamp_s = time.time() - self.video_start_wall_time
                    
                    # Save frame
                    frame_filename = f"frame_{self.frame_count:06d}.jpg"
                    frame_path = self.temp_frame_dir / frame_filename
                    
                    success = cv2.imwrite(str(frame_path), frame)  # ADD
                    if not success:  # ADD
                        # failed to write frame
                        continue
                    
                    # Create Frame object
                    frame_obj = Frame(
                        frame_index=self.frame_count,
                        timestamp_s=video_timestamp_s,
                        timestamp=self._format_timestamp(video_timestamp_s),
                        path=str(frame_path),
                    )
                    
                    # Add to buffer
                    self.frame_buffer.append(frame_obj)
                    self.frame_count += 1
                    
                    # if self.frame_count % 10 == 0:  # ADD
                    #     print(f"Camera: {self.frame_count} frames captured")
                    
                    # Cleanup old frames (keep last 500)
                    if self.frame_count > 500:
                        old_frame_num = self.frame_count - 500
                        old_frame_path = self.temp_frame_dir / f"frame_{old_frame_num:06d}.jpg"
                        if old_frame_path.exists():
                            try:
                                old_frame_path.unlink()
                            except Exception as e:
                                print(f"Cleanup error: {e}")
                    
                    await asyncio.sleep(frame_interval)
                    
                except Exception as e:  # ADD inner exception handler
                    print(f"Camera loop error: {e}")
                    traceback.print_exc()
                    await asyncio.sleep(1.0)  # back off on error
                        
        except Exception as e:  # outer exception
            print(f"Camera loop crashed: {e}")
            traceback.print_exc()
        finally:
            print("Camera loop exiting, releasing camera")  # ADD
            cap.release()
            self.running = False
    
    def _format_timestamp(self, seconds: float) -> str:
        """Format timestamp as MM:SS.mmm"""
        m = int(seconds // 60)
        s = seconds - 60 * m
        return f"{m:02d}:{s:06.3f}"
    
    def _filter_frames_clip(self, frames: list[Frame], max_frames: int = 3) -> list[Frame]:
        """Filter frames using CLIP to select diverse frames."""
        if not CLIP_AVAILABLE or len(frames) <= max_frames:
            return frames[:max_frames]
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("ViT-B/32", device=device)
        
        # Load and preprocess images
        images = []
        for f in frames:
            try:
                img = Image.open(f.path)
                images.append(preprocess(img))
            except Exception:
                continue
        
        if len(images) <= max_frames:
            return frames[:max_frames]
        
        # Encode all images
        image_tensor = torch.stack(images).to(device)
        with torch.no_grad():
            embeddings = model.encode_image(image_tensor)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
        
        # Select diverse frames (greedy selection)
        selected_indices = [0]  # Always include first frame
        remaining_indices = list(range(1, len(frames)))
        
        while len(selected_indices) < max_frames and remaining_indices:
            selected_embs = embeddings[selected_indices]
            remaining_embs = embeddings[remaining_indices]
            
            # Find frame most different from already selected
            similarities = remaining_embs @ selected_embs.T
            min_similarities = similarities.min(dim=1)[0]
            best_idx = min_similarities.argmin().item()
            
            selected_indices.append(remaining_indices[best_idx])
            remaining_indices.pop(best_idx)
        
        return [frames[i] for i in sorted(selected_indices)]
    
    async def _analyze_loop(self) -> None:
        """Background analysis loop - processes windows periodically."""
        last_analysis_time = 0.0  # Video time, not wall clock
        chunk_buffer: list[dict[str, Any]] = [] 
        print("Analysis loop started")  # ADD THIS
        
        while self.running:
            await asyncio.sleep(0.5)  # Check every 500ms
            
            # Get current video time from buffer
            if len(self.frame_buffer) == 0:
                continue
            
            # Use most recent frame's timestamp as current video time
            current_video_time = self.frame_buffer[-1].timestamp_s
            
            # Check if enough time has passed
            if current_video_time - last_analysis_time < self.config.stride_s:
                continue
            
            # Check if we have enough frames for a window
            frames_needed = int(self.camera_fps * self.config.window_s)
            if len(self.frame_buffer) < frames_needed:
                print(f"Not enough frames: {len(self.frame_buffer)} < {frames_needed}")  # ADD THIS
                continue
            
            # Get window frames (most recent N frames)
            window_frames = list(self.frame_buffer)[-frames_needed:]
            w_start = window_frames[0].timestamp_s
            w_end = window_frames[-1].timestamp_s

            # Apply CLIP filtering to reduce frames (run in thread to avoid blocking)
            if len(window_frames) > 3:
                try:
                    window_frames = await asyncio.to_thread(
                        self._filter_frames_clip,
                        window_frames,
                        max_frames=3
                    )
                except Exception as e:
                    print(f"CLIP filtering failed, using all frames: {e}")
                    window_frames = window_frames[:3]  # Fallback: just take first 3

            print(f"Analyzing window [{w_start:.1f}-{w_end:.1f}s] with {len(window_frames)} frames...")
            
            # Build messages using existing function
            with self.state_lock:
                state_snapshot = {
                    "entity_roster": list(self.state.get("entity_roster", [])),
                    "rolling_summary": str(self.state.get("rolling_summary", "")),
                    "chunk_buffer": list(self.state.get("chunk_buffer", [])),
                    "next_summary_at_s": float(self.state.get("next_summary_at_s", self.config.summary_interval_s)),
                    "last_present": list(self.state.get("last_present", [])),
                }
            
            messages = build_window_messages(
                w_start=w_start,
                w_end=w_end,
                window_frames=window_frames,
                state=state_snapshot,
            )
            
            # Call API (blocking, run in thread with timeout)
            try:
                text = await asyncio.wait_for(
                    asyncio.to_thread(
                        request_chat,
                        api_key=self.api_key,
                        model=self.config.vision_model,
                        messages=messages,
                        max_tokens=900,
                        temperature=0.2,
                        timeout_s=60.0,
                        retries=3,
                        json_object=True,
                        # response_schema=WINDOW_RESPONSE_SCHEMA,
                    ),
                    timeout=70.0  # Slightly longer than request timeout
                )
            except asyncio.TimeoutError:
                print(f"API call timed out after 70s in window [{w_start:.1f}-{w_end:.1f}s]")
                last_analysis_time = w_end  # Update even on failure to skip to next window
                continue
            except Exception as e:
                print(f"API error in window [{w_start:.1f}-{w_end:.1f}s]: {e}")
                traceback.print_exc()
                last_analysis_time = w_end  # Update even on failure to skip to next window
                continue
            
            # Parse response
            try:
                parsed = extract_json(text)
            except Exception as e:
                print(f"Parse error in window [{w_start:.1f}-{w_end:.1f}s]: {e}")
                traceback.print_exc()
                last_analysis_time = w_end  # Update even on failure to skip to next window
                continue
            
            # Set defaults
            parsed.setdefault("window", {"start_s": w_start, "end_s": w_end})
            parsed.setdefault("keyframes", [f.path for f in window_frames])
            
            # Update state (with lock)
            with self.state_lock:
                self._update_state_from_window(parsed, chunk_buffer, w_end)
            
            # Store in recent windows
            self.recent_windows.append(parsed)
            
            # Save evidence incrementally (if artifacts enabled)
            if self.paths:
                append_jsonl(self.paths.evidence_jsonl, parsed)
            
            # Save state periodically (every 10 windows or 30 seconds)
            if self.paths and (len(self.recent_windows) % 10 == 0 or time.time() - self._last_state_save > 30):
                with self.state_lock:
                    write_json(self.paths.state_json, self.state)
                self._last_state_save = time.time()
            
            last_analysis_time = w_end
            print(f"Analyzed window [{w_start:.1f}-{w_end:.1f}s] - {len(parsed.get('new_entities', []))} new entities")
    
    def _update_state_from_window(
        self,
        parsed: dict[str, Any],
        chunk_buffer: list[dict[str, Any]],
        w_end: float,
    ) -> None:
        """Update state from window result (exact copy of lines 438-502 from evidence.py)"""
        if isinstance(parsed.get("_error"), dict):
            return
        
        new_entities = parsed.get("new_entities", [])
        present = parsed.get("entities_present", [])
        
        # Handle new entities
        if new_entities:
            roster = list(self.state.get("entity_roster", []))
            known = {e.get("id") for e in roster if isinstance(e, dict)}
            for e in new_entities:
                if isinstance(e, dict) and e.get("id") not in known:
                    roster.append(e)
                    known.add(e.get("id"))
            self.state["entity_roster"] = roster
        
        # Handle referenced entities
        roster = list(self.state.get("entity_roster", []))
        known = {e.get("id") for e in roster if isinstance(e, dict)}
        referenced: set[str] = set()
        for p in present or []:
            if isinstance(p, dict) and isinstance(p.get("id"), str):
                referenced.add(p["id"])
        for rel in parsed.get("relations") or []:
            if isinstance(rel, dict):
                for k in ("subject", "object"):
                    v = rel.get(k)
                    if isinstance(v, str) and v != "unknown":
                        referenced.add(v)
        for rid in sorted(referenced):
            if rid not in known:
                roster.append({"id": rid, "descriptor": "unknown (auto-added; rerun recommended)"})
                known.add(rid)
        self.state["entity_roster"] = roster
        self.state["last_present"] = present
        
        # Add to chunk buffer
        chunk_buffer.append({
            "window": parsed.get("window"),
            "caption": parsed.get("caption", ""),
            "entities_present": parsed.get("entities_present", []),
            "new_entities": parsed.get("new_entities", []),
            "relations": parsed.get("relations", []),
            "on_screen_text": parsed.get("on_screen_text", []),
        })
        self.state["chunk_buffer"] = chunk_buffer
        
        # Handle rolling summary
        if self.config.summary_interval_s > 0:
            next_at = safe_float(self.state.get("next_summary_at_s"), float(self.config.summary_interval_s))
            if w_end + 1e-6 >= next_at and chunk_buffer:
                print(f"Updating rolling summary at t≈{w_end:.1f}s")
                sum_messages = build_summary_messages(
                    rolling_summary=str(self.state.get("rolling_summary", "")),
                    chunk_windows=chunk_buffer,
                )
                try:
                    sum_text = request_chat(
                        api_key=self.api_key,
                        model=self.config.summary_model,
                        messages=sum_messages,
                        max_tokens=350,
                        temperature=0.2,
                        timeout_s=60.0,
                        retries=3,
                        json_object=False,
                    )
                    if isinstance(sum_text, str) and sum_text.strip():
                        self.state["rolling_summary"] = sum_text.strip()
                    self.state["chunk_buffer"] = []
                    while next_at <= w_end + 1e-6:
                        next_at += float(self.config.summary_interval_s)
                    self.state["next_summary_at_s"] = next_at
                except Exception as e:
                    print(f"Summary update error: {e}")
    
    def query(self, question: str) -> str:
        """Answer question using current state."""
        with self.state_lock:
            entity_roster = list(self.state.get("entity_roster", []))
            rolling_summary = str(self.state.get("rolling_summary", ""))
            last_present = list(self.state.get("last_present", []))
        
        # Get currently present from last window + recent windows for robustness
        currently_present: set[str] = set()
        # Use last_present (most recent window)
        for entity in last_present:
            if isinstance(entity, dict) and isinstance(entity.get("id"), str):
                currently_present.add(entity["id"])
        # Also check last 3 windows in case last window had issues
        for window in list(self.recent_windows)[-3:]:
            for entity in window.get("entities_present", []):
                if isinstance(entity, dict) and isinstance(entity.get("id"), str):
                    currently_present.add(entity["id"])
        
        # Separate currently visible vs historical entities
        currently_visible_entities = [
            e for e in entity_roster 
            if isinstance(e, dict) and e.get("id") in currently_present
        ]
        historical_entities = [
            e for e in entity_roster 
            if isinstance(e, dict) and e.get("id") not in currently_present
        ]
        
        context = {
            "currently_visible_entities": currently_visible_entities,
            "historical_entities": historical_entities,
            "rolling_summary": rolling_summary,
            "recent_windows_count": len(self.recent_windows),
            "timestamp": time.time(),
        }
        
        messages = [
            {
                "role": "system",
                "content": (
                    "You answer questions about a live video feed using the provided entity information. "
                    "Entities have stable IDs like E1, E2.\n\n"
                    "IMPORTANT: The 'currently_visible_entities' list contains entities that are visible RIGHT NOW "
                    "in recent video windows. The 'historical_entities' list contains entities that were visible "
                    "earlier but are NO LONGER VISIBLE.\n\n"
                    "When answering questions about current state (e.g., 'is there still a spoon?', 'what is visible now?'), "
                    "ONLY use entities from 'currently_visible_entities'. For questions about past events, you may "
                    "reference 'historical_entities'.\n\n"
                    "Answer based only on the provided context. If information isn't available, say so."
                ),
            },
            {
                "role": "user",
                "content": f"Question: {question}\n\nContext:\n{json.dumps(context, indent=2, ensure_ascii=False)}",
            },
        ]
        
        # Blocking call (could make async if needed)
        answer = request_chat(
            api_key=self.api_key,
            model=self.config.answer_model,
            messages=messages,
            max_tokens=400,
            temperature=0.3,
            timeout_s=30.0,
            retries=2,
            json_object=False,
        )
        
        return answer.strip()
    
    def get_current_state(self) -> dict[str, Any]:
        """Get current state for diagnostics."""
        with self.state_lock:
            return {
                "entity_count": len(self.state.get("entity_roster", [])),
                "entities": list(self.state.get("entity_roster", [])),
                "rolling_summary": str(self.state.get("rolling_summary", "")),
                "frame_count": self.frame_count,
                "buffer_size": len(self.frame_buffer),
                "recent_windows": len(self.recent_windows),
            }
    
    async def start(self) -> None:
        """Start camera and analysis."""
        self.running = True
        self.camera_task = asyncio.create_task(self.start_camera())
        self.analysis_task = asyncio.create_task(self._analyze_loop())
    
    def stop(self) -> None:
        """Stop camera and analysis."""
        self.running = False
        if self.camera_task:
            self.camera_task.cancel()
        if self.analysis_task:
            self.analysis_task.cancel()
    
    async def cleanup(self) -> None:
        """Cleanup resources and save artifacts."""
        self.stop()
        # Wait for tasks to finish
        if self.camera_task:
            try:
                await self.camera_task
            except asyncio.CancelledError:
                pass
        if self.analysis_task:
            try:
                await self.analysis_task
            except asyncio.CancelledError:
                pass
        
        # Save final artifacts if artifacts_dir was set
        if self.paths and len(self.recent_windows) > 0:
            print("Saving artifacts...")
            # Final state save
            with self.state_lock:
                write_json(self.paths.state_json, self.state)
            
            # Create frames index from buffer
            frames_index = []
            for frame in self.frame_buffer:
                frames_index.append({
                    "frame_index": frame.frame_index,
                    "timestamp_s": frame.timestamp_s,
                    "timestamp": frame.timestamp,
                    "path": frame.path,
                })
            if frames_index:
                self.paths.frames_index_jsonl.parent.mkdir(parents=True, exist_ok=True)
                with self.paths.frames_index_jsonl.open("w", encoding="utf-8") as f:
                    for rec in frames_index:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            
            # Build entity vectors (expensive, but one-time on exit)
            try:
                print("Building entity vectors...")
                build_entity_vector_index(
                    api_key=self.api_key,
                    evidence_jsonl=self.paths.evidence_jsonl,
                    state_json=self.paths.state_json,
                    out_npz=self.paths.entity_vectors_npz,
                    out_meta_json=self.paths.entity_vectors_meta_json,
                    embedding_model=self.config.embedding_model,
                    overwrite=True,
                )
            except Exception as e:
                print(f"Warning: Failed to build entity vectors: {e}")
                traceback.print_exc()
            
            # Create global summary (expensive, but one-time on exit)
            try:
                print("Creating global summary...")
                summarize_captions(
                    api_key=self.api_key,
                    evidence_jsonl=self.paths.evidence_jsonl,
                    out_json=self.paths.global_summary_json,
                    errors_jsonl=self.paths.errors_jsonl,
                    model=self.config.summary_model,
                    overwrite=True,
                )
            except Exception as e:
                print(f"Warning: Failed to create global summary: {e}")
                traceback.print_exc()
            
            print(f"Artifacts saved to: {self.paths.run_dir}")


async def main():
    """Example usage."""
    # Load API key from .env file or environment variable
    env_file = Path(".env")
    api_key = get_openai_api_key(env_file)

    config = LiveVideoRAGConfig()

    # Generate a unique run ID for artifacts
    run_id = f"live_{int(time.time())}"
    artifacts_dir = Path("artifacts/runs") / run_id

    rag = LiveVideoRAG(
        config=config,
        api_key=api_key,
        camera_id=0,
        camera_fps=10,
        artifacts_dir=artifacts_dir,  # Enable artifact saving
    )
    
    print("Starting camera and analysis...")
    await rag.start()
    
    # Wait for initial context
    print("Building context (waiting 15 seconds)...")
    await asyncio.sleep(15)
    
    # Interactive query loop
    print("\nReady! Ask questions (type 'quit' to exit, 'state' to see state)")
    while True:
        try:
            # Non-blocking input to avoid freezing event loop
            question = await asyncio.to_thread(input, "\nAsk: ")
            question = question.strip()
            
            if question.lower() in ["quit", "exit", "q"]:
                break
            
            if question.lower() == "state":
                state = rag.get_current_state()
                print(json.dumps(state, indent=2, ensure_ascii=False))
                continue
            
            if not question:
                continue
            
            print("Thinking...")
            answer = rag.query(question)
            print(f"\n{answer}\n")
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
            traceback.print_exc()
    
    await rag.cleanup()
    print("Stopped.")


if __name__ == "__main__":
    asyncio.run(main())
    