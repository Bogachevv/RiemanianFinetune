#!/bin/bash

# CMD="wandb sync ./wandb/offline-run-20240914_094538-dxo6a5u8"
CMD="wandb sync --sync-all"
run_cmd(){
	$CMD
}
 

while true;
do
	run_cmd

	ALIVE="$(mj | grep -i 'anaumov')"
	if [[ $ALIVE == '' ]];
	then
		echo "All task finished"
		break
	fi	

	echo "Press 'e' key to stop the script, press any key to force sync"
	read -t 600 -n 1 key
	echo "Key pressed: $key"
	
	if [[ $key == "e" ]]; 
	then
		echo "Exiting..."
		break
	fi

done
