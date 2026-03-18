for p in $(grep "path =" .gitmodules | awk '{print $3}'); do
	echo "================================================================================"
	echo "Update submodule $p"
    cd $p
    git pull
    cd - >/dev/null
	# new line
done

git pull
