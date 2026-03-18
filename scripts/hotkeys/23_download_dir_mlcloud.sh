#!/bin/bash

mkdir -p "$1"

rsync -avz --info=progress2 galvani2:/mnt/lustre/work/geiger/gwb581/lead/$1/ "$1"/
