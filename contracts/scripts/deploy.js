const hre = require("hardhat");

async function main() {
    const network = hre.network.name;
    if (network === "hardhat" || network === "localhost") {
        throw new Error(
            `Refusing to deploy to ${network}. SieveDB deploys exclusively ` +
            `to Sepolia. Use: npm run deploy:sepolia`
        );
    }

    const [deployer] = await hre.ethers.getSigners();
    console.log(`Deploying to network: ${network}`);
    console.log(`Deployer address: ${deployer.address}`);

    const balance = await hre.ethers.provider.getBalance(deployer.address);
    console.log(`Deployer balance: ${hre.ethers.formatEther(balance)} ETH`);

    const TableRegistry = await hre.ethers.getContractFactory("TableRegistry");
    const registry = await TableRegistry.deploy();
    await registry.waitForDeployment();

    const address = await registry.getAddress();
    const deployTx = registry.deploymentTransaction();
    console.log(`TableRegistry deployed to: ${address}`);
    console.log(`Deploy tx hash: ${deployTx.hash}`);

    console.log("Waiting for 5 confirmations...");
    await deployTx.wait(5);

    const fs = require("fs");
    const deployInfo = {
        address: address,
        network: network,
        chainId: Number((await hre.ethers.provider.getNetwork()).chainId),
        deployer: deployer.address,
        txHash: deployTx.hash,
        blockNumber: deployTx.blockNumber,
        timestamp: new Date().toISOString()
    };
    const outFile = `deploy-info.${network}.json`;
    fs.writeFileSync(outFile, JSON.stringify(deployInfo, null, 2));
    console.log(`Deploy info written to ${outFile}`);

    if (process.env.ETHERSCAN_API_KEY) {
        console.log("Verifying on Etherscan...");
        try {
            await hre.run("verify:verify", { address: address, constructorArguments: [] });
            console.log("Verified on Etherscan");
        } catch (err) {
            console.warn(`Verification skipped/failed: ${err.message}`);
        }
    }
}

main().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
