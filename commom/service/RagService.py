from commom.Base import Base
from pathlib import Path
from datetime import datetime
import logging
import time
import json

logger = logging.getLogger(__name__)


class RagService(Base):

    def __init__(self, hostname: str, port:int):
        self.hostname: str = hostname
        self.port: int = port
        self.base_url: str = f'{hostname}:{port}'
        # _BASE_URL = 'http://localhost:8000/'

    def _get(self, url: str, **kwargs):
        return super()._get(f'{self.base_url}/{url}', **kwargs)

    def _post(self, url: str, **kwargs):
        return super()._post(f'{self.base_url}/{url}', **kwargs)
    
    def get_respose(self, prompt: str):
        body = {"question": prompt}
        response = self._post('query', json=body)
        return response.json()

    def batch_generation(self, question_batch: list[dict], destiny_path: Path | str | None, disk_only: bool = True):
        '''
        Return the data in memory (as a dictionary) or load the inferencess into disk, in the specific path.
        '''
        destiny_path = self._init_runfolder(destiny_path)
        
        batch_response = {}
        errors = []
        batch_size = len(question_batch)
        success_count = 0

        mt_start_process = time.perf_counter()
        dt_start_process = datetime.now()

        for batch_index, q_info in enumerate(question_batch):
            index = q_info['id']
            question = q_info['pregunta']
            try:
                logger.info(f"Processing question {index}")
                response = self.get_respose(question)
                response_path = destiny_path / f"q{index:04d}.json"
                with open(response_path, "w", encoding="utf-8") as f:
                    json.dump(response, f, indent=2, ensure_ascii=False)
                if not disk_only:
                    batch_response[f"{index:04d}"] = response
                success_count += 1

            except Exception as e:
                logger.exception(f"Error processing question {index}")
                errors.append({
                    "batch_index": batch_index,
                    "question_id": index,
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                })
        mt_end_process = time.perf_counter()
        dt_end_process = datetime.now()

        total_time = (dt_end_process - dt_start_process) * 1e6
        avg_time = total_time / success_count if success_count > 0 else None
        metadata = {
            "summary": {
                "total": batch_size,
                "success": success_count,
                "errors": len(errors),
            },
            "timing": {
                "started_at": dt_start_process.isoformat(),
                "finished_at": dt_end_process.isoformat(),
                "total_seconds": total_time,
                "avg_seconds_per_inference": avg_time,

                "total_process": {
                    "value": total_time,
                    "unit": "us"
                },
                "avg_seconds_per_inference": {
                    "value": avg_time,
                    "unit": "us"
                },
            },
            "errors": errors,
        }

        metadata_path = destiny_path / "metadata.json"
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        output = {'metadata': metadata}
        if not disk_only:
            output["batch_response"] = batch_response

        return output

