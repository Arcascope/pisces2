# 1. Build base image (as usual)
bash build_docker.sh

# 2. Build the MakaraNet run image
docker build -t pisces2-makara -f Dockerfile.makara .

# 3. Run it
docker run --gpus all --ipc=host -v $PWD:/home/ubuntu/workspace pisces2-makara
