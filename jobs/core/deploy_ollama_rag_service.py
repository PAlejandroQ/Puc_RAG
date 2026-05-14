from pathlib import Path

from commom.utils.yaml import load_yaml_config
from commom.service.connection.SSHManager import SSHManager
from commom.service.connection.LocalTunnelManager import LocalTunnelManager
from commom.files.RenderTemplate import TemplateRenderer


cluster_config = load_yaml_config("jobs/auth.yaml")
service_config = load_yaml_config("jobs/core/config.yaml")

# cluster variables
CLUSTER_IP              = cluster_config['cluster']['ip']
CLUSTER_USER            = cluster_config['cluster']['user']
CLUSTER_SECRET_KEY      = cluster_config['ssh']['key_path']
CLUSTER_INTERNAL_IPS    = cluster_config['nodes']
CLUSTER_WORDIR_PATH     = cluster_config['paths']['workdir']

# Local config
LOCAL_OUTPUT_FILES_PATH     = Path('output/test_autodeploy')
LOCAL_TEMPLATES_FOLDER_PATH = Path(cluster_config['templates']['path'])

# Service config
SERVICE_NAME            = service_config['service']['name']
SERVICE_NODE            = service_config['service']['deployment']['node']
SERVICE_INTERNAL_IP     = CLUSTER_INTERNAL_IPS[SERVICE_NODE]
SERVICE_INTERNAL_PORT   = service_config['service']['template']['variables']['port']
SERVICE_LOCAL_PORT      = service_config['service']['deployment']['ports']['local']

# Runner File Generation
SERVICE_TEMPLATE         = service_config['service']['template']['name']
SERVICE_VARS             = service_config['service']['template']['variables']
SERVICE_VARS['job_name'] = f"{SERVICE_NAME.replace('_', '-')}-job"
LOCAL_RUNNER_FILENAME    = f'run_{SERVICE_NAME}.srm'
SERVICE_RUNNER_FILENAME  = f'run_{SERVICE_NAME}_autorun.srm'

# Tunnel Variables
TUNNEL_ALIAS = f'tunnel_{SERVICE_NAME}'


if __name__ == "__main__":
    # Rendering the template
    renderizer = TemplateRenderer(
        output_path=LOCAL_OUTPUT_FILES_PATH,
        templates_folder=LOCAL_TEMPLATES_FOLDER_PATH
    )
    renderizer.render_to_file(
        template_name=SERVICE_TEMPLATE,
        variables=SERVICE_VARS,
        output_filename=LOCAL_RUNNER_FILENAME
    )

    # Uploading file
    cluster_connection = SSHManager(
        hostname=CLUSTER_IP,
        username=CLUSTER_USER,
        key_filename=CLUSTER_SECRET_KEY 
    )
    cluster_connection.set_cwd(CLUSTER_WORDIR_PATH)
    cluster_connection.upload_file(
        origin=f'{LOCAL_OUTPUT_FILES_PATH / LOCAL_RUNNER_FILENAME}',
        destiny=f'{CLUSTER_WORDIR_PATH}/{SERVICE_RUNNER_FILENAME}'
    )

    # Running the slurm proccess using sbatch
    cluster_connection.exec_command(f'dos2unix {SERVICE_RUNNER_FILENAME}')
    cluster_connection.exec_command(f'sbatch --nodelist={SERVICE_NODE} {SERVICE_RUNNER_FILENAME}')

    # Creating the tunnel forward
    tunnel = LocalTunnelManager(
        tunnel_name = TUNNEL_ALIAS,
        cluster_ip=CLUSTER_IP,
        cluster_user=CLUSTER_USER,
        client_keys=[CLUSTER_SECRET_KEY],
        internal_ip=SERVICE_INTERNAL_IP,
        internal_port=SERVICE_INTERNAL_PORT,
        local_port=SERVICE_LOCAL_PORT
    )
    tunnel.start_detached()