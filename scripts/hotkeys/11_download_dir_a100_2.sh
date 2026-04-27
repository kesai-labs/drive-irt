#!/bin/bash

mkdir -p "$1"

HOSTNAME=$(hostname)
if [ "$HOSTNAME" = "galvani-xbm002" ]; then
    # On avg-a100-1, connect to avg-a100-2 via internal IP
    rsync -avz --info=progress2 long@192.168.222.237:/home/long/Desktop/code/alpasim-metric/$1/ "$1"/
else
    # From local machine, use SSH config alias
    rsync -avz --info=progress2 avg-a100-2:/home/long/Desktop/code/alpasim-metric/$1/ "$1"/
fi
