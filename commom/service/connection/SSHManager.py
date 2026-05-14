from paramiko import SSHClient, AutoAddPolicy
import logging

logger = logging.getLogger(__name__)


class SSHManager:

    def __init__(self, **kwargs):

        self.client = SSHClient()
        self.client.set_missing_host_key_policy(AutoAddPolicy())
        self.client.connect(**kwargs)

        self.sftp = self.client.open_sftp()
        self.shell = None
        self.cwd = None

    def set_cwd(self, path: str):
        self.cwd = path

    def exec_command(self, command: str):
        
        logger.info(
            f'Executing command: {command}'
        )

        if self.cwd:
            command = f'cd "{self.cwd}" && {command}'        

        stdin, stdout, stderr = self.client.exec_command(command)

        stdout_text = stdout.read().decode()
        stderr_text = stderr.read().decode()
        exit_status = stdout.channel.recv_exit_status()

        if stdout_text.strip():
            logger.info(stdout_text.strip())

        if stderr_text.strip():
            logger.error(stderr_text.strip())

        logger.info(
            f'Exit status: {exit_status}'
        )
        
        result = {
            "stdout": stdout_text,
            "stderr": stderr_text,
            "exit_status": exit_status
        }
        return result

    def upload_file(self, origin: str, destiny: str):
        self.sftp.put(origin, destiny)

    def download_file(self, origin: str, destiny: str):
        self.sftp.get(origin, destiny)

    # -------------------------
    # Shell persistente opcional
    # -------------------------

    def open_shell(self):
        if self.shell is None:
            self.shell = self.client.invoke_shell()
            if self.cwd:
                self.send_shell_command(f'cd "{self.cwd}"')

    def close_shell(self):
        if self.shell:
            self.shell.close()
            self.shell = None

    # def send_shell_command(self, command: str):
    #     if self.shell is None:
    #         raise RuntimeError("Shell not initialized")
            
    #     self.shell.send(command + "\n")

    #     while True:
    #         if self.shell.recv_ready():
    #             output = self.shell.recv(4096).decode()
    #             print(output, end="")

    def send_shell_command(self, command: str):

        sentinel = "__DONE__"

        self.shell.send(
            f'{command}; echo "{sentinel}"\n'
        )
        output = ""

        while sentinel not in output:
            if self.shell.recv_ready():
                chunk = self.shell.recv(4096).decode()
                print(chunk, end="")
                output += chunk

        return output.replace(sentinel, "")

    def close(self):
        self.close_shell()
        self.sftp.close()
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
