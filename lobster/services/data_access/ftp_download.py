"""FTP download with retry, shared by the MassIVE and PRIDE services."""

import ftplib  # nosec B402 # PRIDE and MassIVE serve FTP only
import time
from pathlib import Path
from typing import Optional

from lobster.utils.logger import get_logger

logger = get_logger(__name__)


def download_ftp_file(
    ftp_url: str, output_path: Path, max_retries: int = 3
) -> Optional[Path]:
    """
    Download a file from FTP with retry logic.

    A server that refuses SIZE still downloads: the size is only used for the
    log line, so an unknown size is not an error.

    Args:
        ftp_url: FTP URL
        output_path: Local path to save file
        max_retries: Maximum retry attempts

    Returns:
        Path to downloaded file, or None if failed
    """
    # Parse FTP URL
    if not ftp_url.startswith("ftp://"):
        logger.error(f"Invalid FTP URL: {ftp_url}")
        return None

    url_parts = ftp_url.replace("ftp://", "").split("/", 1)
    if len(url_parts) != 2:
        logger.error(f"Cannot parse FTP URL: {ftp_url}")
        return None

    host, remote_path = url_parts
    logger.info(f"Downloading from FTP: {host}/{remote_path}")

    for attempt in range(max_retries):
        try:
            ftp = ftplib.FTP(host, timeout=60)  # nosec B321 # FTP-only host
            ftp.login()  # Anonymous login
            ftp.set_pasv(True)

            # Get file size
            try:
                file_size = ftp.size(remote_path)
                logger.info(
                    f"File size: {file_size / 1024 / 1024:.1f} MB"
                    if file_size
                    else "Size unknown"
                )
            except Exception:
                file_size = None

            # Download
            with open(output_path, "wb") as f:
                ftp.retrbinary(f"RETR {remote_path}", f.write)

            ftp.quit()
            logger.info(f"Downloaded: {output_path.name}")
            return output_path

        except ftplib.error_perm as e:
            logger.error(f"FTP permission error: {e}")
            return None

        except (ftplib.error_temp, ConnectionError, TimeoutError) as e:
            logger.warning(f"FTP error (attempt {attempt + 1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                wait_time = 2**attempt
                logger.info(f"Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                logger.error(
                    f"Failed to download {ftp_url} after {max_retries} attempts"
                )
                return None

        except Exception as e:
            logger.error(f"Unexpected error downloading from FTP: {e}")
            return None

    return None
