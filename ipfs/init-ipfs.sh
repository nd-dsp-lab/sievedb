#!/bin/bash
set -e

if [ ! -f /data/ipfs/config ]; then
    ipfs init --profile=server
fi

cp /swarm.key /data/ipfs/swarm.key

ipfs config Addresses.API /ip4/0.0.0.0/tcp/5001
ipfs config Addresses.Gateway /ip4/0.0.0.0/tcp/8080

if [ "$ANNOUNCE_ADDRESS" != "" ]; then
    ipfs config --json Addresses.Announce "[\"$ANNOUNCE_ADDRESS\"]"
fi

ipfs config --json Addresses.NoAnnounce '[]'
ipfs config --json Swarm.AddrFilters '[]'

ipfs config --json API.HTTPHeaders.Access-Control-Allow-Origin '["*"]'
ipfs config --json API.HTTPHeaders.Access-Control-Allow-Methods '["PUT", "POST", "GET"]'

ipfs config --json Swarm.ConnMgr.HighWater 200
ipfs config --json Swarm.ConnMgr.LowWater 100

ipfs config --json Swarm.ResourceMgr.Enabled false

ipfs bootstrap rm --all

if [ "$BOOTSTRAP_NODE_HOST" != "" ]; then
    for i in $(seq 1 30); do
        BOOTSTRAP_ID=$(wget -qO- "http://${BOOTSTRAP_NODE_HOST}:5001/api/v0/id" --post-data='' 2>/dev/null | sed -n 's/.*"ID":"\([^"]*\)".*/\1/p')
        if [ "$BOOTSTRAP_ID" != "" ]; then
            break
        fi
        echo "Waiting for bootstrap node... attempt $i"
        sleep 2
    done
    if [ "$BOOTSTRAP_ID" != "" ]; then
        MADDR="/ip4/${BOOTSTRAP_NODE_HOST}/tcp/4001/p2p/${BOOTSTRAP_ID}"
        echo "Adding bootstrap: $MADDR"
        ipfs bootstrap add "$MADDR"
    else
        echo "WARNING: Could not discover bootstrap peer ID"
    fi
fi

exec ipfs daemon --migrate=true --enable-gc
