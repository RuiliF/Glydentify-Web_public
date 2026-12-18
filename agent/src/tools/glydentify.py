import os
import shutil
import subprocess
from typing import List, Dict, Any

import pandas as pd
from langchain_core.tools import tool

# Upper bound on a single Docker inference run, in seconds. Override with
# GLYDENTIFY_DOCKER_TIMEOUT.
GLYDENTIFY_DOCKER_TIMEOUT = int(os.getenv("GLYDENTIFY_DOCKER_TIMEOUT", "1800"))


def _extract_attention_from_df(df: pd.DataFrame) -> List[float] | None:
    """
    Try to extract a 1D attention vector from a Glydentify CSV.
    This is intentionally flexible so the container can expose different
    column names without breaking the wrapper.
    """
    candidate_cols = ["attention", "attention_score", "attn", "attn_score"]
    for col in candidate_cols:
        if col in df.columns:
            try:
                return [float(x) for x in df[col].tolist()]
            except Exception:
                continue
    return None


@tool
def run_glydentify_inference(
    input_dir: str,
    checkpoint: str,
    model_type: str = "saprot",
    batch_size: int = 6,
    plddt_threshold: float = 70.0,
    device: str = "cuda:0",
    parse_only: bool = False,
) -> Dict[str, Any]:
    """
    Run Glydentify GTDonorPredictor inference via its Docker container.

    This wrapper is designed to be used both as a LangChain tool and as a
    direct Python function from within the agent nodes.
    """
    if not os.path.isabs(input_dir):
        return {"error": f"Input directory '{input_dir}' must be an absolute path."}

    if not os.path.exists(input_dir):
        return {"error": f"Input path '{input_dir}' does not exist on the host system."}

    host_mount_dir = input_dir if os.path.isdir(input_dir) else os.path.dirname(input_dir)
    docker_mount_dir = "/app/data/inference_input"

    if os.path.isdir(input_dir):
        docker_input_path = docker_mount_dir
    else:
        docker_input_path = f"{docker_mount_dir}/{os.path.basename(input_dir)}"

    docker_cmd = [
        "docker",
        "run",
        "--rm",
        # Real PID 1 inside the container, so orphaned workers get reaped instead
        # of holding the container -- and its GPU memory -- open.
        "--init",
        "--gpus",
        "all",
        "-v",
        f"{host_mount_dir}:{docker_mount_dir}",
        "glydentify",
        "python",
        "scripts/inference.py",
        docker_input_path,
        "--checkpoint",
        checkpoint,
        "--model_type",
        model_type,
        "--batch_size",
        str(batch_size),
        "--plddt_threshold",
        str(plddt_threshold),
    ]

    if parse_only:
        docker_cmd.append("--parse")

    if device:
        docker_cmd.extend(["--device", device])

    print(f"Executing command: {' '.join(docker_cmd)}")

    try:
        # Bounded: a hung container holds GPU memory indefinitely, and --rm
        # only removes it once it exits. Without a timeout a single stuck run
        # leaks a GPU slot until someone notices.
        result = subprocess.run(
            docker_cmd,
            capture_output=True,
            text=True,
            check=True,
            timeout=GLYDENTIFY_DOCKER_TIMEOUT,
        )

        predictions_file = ""
        output_data: Dict[str, Any] = {"stdout": result.stdout, "stderr": result.stderr}

        for file in os.listdir(host_mount_dir):
            if file.endswith(f"{model_type}_predictions_{plddt_threshold}.csv"):
                predictions_file = os.path.join(host_mount_dir, file)
                break
            if file.endswith(f"{model_type}_probs.npy"):
                predictions_file = os.path.join(host_mount_dir, file)
                break

        if predictions_file and predictions_file.endswith(".csv"):
            df = pd.read_csv(predictions_file)
            output_data["summary"] = df.to_dict(orient="records")
            output_data["predictions_csv"] = predictions_file

            attention = _extract_attention_from_df(df)
            if attention is not None:
                output_data["attention_scores"] = attention

        elif predictions_file and predictions_file.endswith(".npy"):
            output_data["summary"] = f"Raw probabilities saved to: {predictions_file}"
            output_data["predictions_npy"] = predictions_file
        else:
            output_data["summary"] = (
                "Inference completed, but no prediction CSV or NPY file was found in the output directory."
            )
            output_data["logs"] = result.stdout[-500:]

        return output_data

    except subprocess.TimeoutExpired:
        return {
            "error": (
                f"Docker inference exceeded {GLYDENTIFY_DOCKER_TIMEOUT}s and was abandoned. "
                "The container may still be running and holding GPU memory; check "
                "`docker ps` and remove it."
            )
        }
    except subprocess.CalledProcessError as e:
        error_msg = f"Docker inference failed with return code {e.returncode}.\n"
        error_msg += f"Stdout: {e.stdout}\n"
        error_msg += f"Stderr: {e.stderr}"
        return {"error": error_msg}
    except Exception as e:
        return {"error": f"An unexpected error occurred: {str(e)}"}


def run_glydentify_annotate(
    pdb_path: str,
    checkpoint: str,
    target_donor: str,
    model_type: str = "saprot",
    plddt_threshold: float = 70.0,
    device: str = "cuda:0",
) -> Dict[str, Any]:
    """
    Run Glydentify scripts/annotate.py to write per-residue attention scores
    into the PDB B-factor column for the given predicted donor.

    Works by copying the PDB to a temp subdirectory, running the Docker
    container, then reading back the attention-annotated structure.
    Returns {"annotated_pdb": <str>} on success or {"error": <msg>} on failure.
    """
    if not os.path.exists(pdb_path):
        return {"error": f"PDB file '{pdb_path}' does not exist."}

    # Isolated temp directory so we don't overwrite the original PDB
    annot_dir = os.path.join(os.path.dirname(os.path.abspath(pdb_path)), "_attn_annot_tmp")
    os.makedirs(annot_dir, exist_ok=True)

    dest_pdb = os.path.join(annot_dir, os.path.basename(pdb_path))
    shutil.copy2(pdb_path, dest_pdb)

    docker_mount_dir = "/app/data/annot_input"
    docker_cmd = [
        "docker", "run", "--rm", "--init", "--gpus", "all",
        "-v", f"{annot_dir}:{docker_mount_dir}",
        "glydentify",
        "python", "scripts/annotate.py",
        docker_mount_dir,
        "--checkpoint", checkpoint,
        "--model_type", model_type,
        "--plddt_threshold", str(plddt_threshold),
        "--target_donor", target_donor.lower(),
        "--device", device,
    ]

    print(f"Executing annotate: {' '.join(docker_cmd)}")

    try:
        result = subprocess.run(
            docker_cmd, capture_output=True, text=True, check=True,
            timeout=GLYDENTIFY_DOCKER_TIMEOUT,
        )

        if os.path.exists(dest_pdb):
            with open(dest_pdb, "r") as f:
                annotated_pdb = f.read()
            return {"annotated_pdb": annotated_pdb, "stdout": result.stdout}
        else:
            return {
                "error": "Annotated PDB not found after annotation.",
                "stdout": result.stdout,
                "stderr": result.stderr,
            }

    except subprocess.TimeoutExpired:
        return {
            "error": (
                f"Docker annotate exceeded {GLYDENTIFY_DOCKER_TIMEOUT}s and was abandoned. "
                "The container may still be running and holding GPU memory; check "
                "`docker ps` and remove it."
            )
        }
    except subprocess.CalledProcessError as e:
        return {"error": f"Docker annotate failed (rc={e.returncode}): {e.stderr[-500:]}"}
    except Exception as e:
        return {"error": f"Annotate error: {str(e)}"}
