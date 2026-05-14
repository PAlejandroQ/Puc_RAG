import asyncssh
import subprocess
import json
import os
import sys
import json
import psutil
import subprocess
import asyncssh
from pathlib import Path


class LocalTunnelManager:

    BASE_DIR = Path.home() / ".local_tunnels"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    
    def __init__(
        self,
        # others params
        tunnel_name: str,
        # Techical params
        cluster_ip: str, 
        cluster_user: str, 
        client_keys: list[str], 
        internal_ip: str, 
        internal_port: int, 
        local_port: int,
    ):  
        self.tunnel_name = tunnel_name
        self.cluster_ip: str = cluster_ip
        self.cluster_user: str = cluster_user
        self.client_keys: list[str] = client_keys
        self.internal_ip: str = internal_ip
        self.internal_port: int = int(internal_port)
        self.local_port: int = int(local_port)

    @property
    def pid_file(self):
        return self.BASE_DIR / f"{self.tunnel_name}.pid"
    
    @property
    def config_file(self):
        return self.BASE_DIR / f"{self.tunnel_name}.json"
    
    # ------------------------------------------------
    # Notebook / manual mode
    # ------------------------------------------------

    async def create_tunnel(self):        
        conn = await asyncssh.connect(
            self.cluster_ip,
            username=self.cluster_user,
            client_keys=self.client_keys,
            keepalive_interval=30,
            keepalive_count_max=10
        )

        listener = await conn.forward_local_port(
            '127.0.0.1',
            self.local_port,
            self.internal_ip,
            self.internal_port
        )

        print(
            f"Tunnel active: "
            f"127.0.0.1:{self.local_port} "
            f"-> {self.internal_ip}:{self.internal_port}"
        )
        
        return conn, listener
    
    # ------------------------------------------------
    # Persistent mode
    # ------------------------------------------------

    async def run_tunnel(self):

        conn, listener = await self.create_tunnel()

        try:
            print("Persistent tunnel active")
            await listener.wait_closed()
        finally:
            listener.close()
            conn.close()

    # ------------------------------------------------
    # Detached/background mode
    # ------------------------------------------------

    def start_detached(self):

        if self.pid_file.exists():
            with open(self.pid_file) as f:
                pid = int(f.read())

            if psutil.pid_exists(pid):
                raise RuntimeError(
                    f"Tunnel already running (PID={pid})"
                )
            
            # stale pid file cleanup
            self.pid_file.unlink(missing_ok=True)

        # save config
        with open(self.config_file, "w") as f:
            json.dump(self.__dict__, f)

        process = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "run",
                str(self.config_file)
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )

        with open(self.pid_file, "w") as f:
            f.write(str(process.pid))
        print(f"Tunnel started in background (PID={process.pid})")

    def stop_detached(self):
        if not self.pid_file.exists():
            print("No tunnel running")
            return
        with open(self.pid_file) as f:
            pid = int(f.read())

        if psutil.pid_exists(pid):
            process = psutil.Process(pid)
            process.terminate()
            process.wait(timeout=10)

        self.pid_file.unlink(missing_ok=True)
        self.config_file.unlink(missing_ok=True)
        print(f"Tunnel stopped (PID={pid})")
