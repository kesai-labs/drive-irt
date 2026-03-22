#!/bin/bash

mkdir -p "$1"

rsync -avz --info=progress2 office-pc-5090:/home/nguyen/Desktop/code/alpasim-metric/$1/ "$1"/
