const { expect } = require("chai");
const { ethers } = require("hardhat");

describe("TableRegistry", function () {
    let registry, owner, user1, user2;

    beforeEach(async function () {
        [owner, user1, user2] = await ethers.getSigners();
        const TableRegistry = await ethers.getContractFactory("TableRegistry");
        registry = await TableRegistry.deploy();
        await registry.waitForDeployment();
    });

    describe("Table Registration", function () {
        it("should register a new table", async function () {
            await registry.registerTable(
                "lineitem",
                "QmRootCID123",
                "CREATE TABLE lineitem (l_orderkey INT, l_quantity DECIMAL)",
                ["l_quantity", "l_extendedprice"]
            );

            const [rootCID, schema, partAttrs, tableOwner] =
                await registry.getTableMeta("lineitem");
            expect(rootCID).to.equal("QmRootCID123");
            expect(partAttrs.length).to.equal(2);
            expect(tableOwner).to.equal(owner.address);
        });

        it("should reject duplicate table names", async function () {
            await registry.registerTable("t1", "cid1", "schema1", []);
            await expect(
                registry.registerTable("t1", "cid2", "schema2", [])
            ).to.be.revertedWith("Table already exists");
        });

        it("should list all tables", async function () {
            await registry.registerTable("t1", "cid1", "s1", []);
            await registry.registerTable("t2", "cid2", "s2", []);
            const tables = await registry.getAllTables();
            expect(tables).to.deep.equal(["t1", "t2"]);
        });
    });

    describe("Root CID Updates", function () {
        beforeEach(async function () {
            await registry.registerTable("orders", "QmOld", "schema", ["o_totalprice"]);
        });

        it("should update root CID", async function () {
            await registry.updateRootCID("orders", "", "QmNew");
            const [rootCID] = await registry.getTableMeta("orders");
            expect(rootCID).to.equal("QmNew");
        });

        it("should update per-attribute CID", async function () {
            await registry.updateRootCID("orders", "o_totalprice", "QmAttrCID");
            const cid = await registry.getAttrRootCID("orders", "o_totalprice");
            expect(cid).to.equal("QmAttrCID");
        });

        it("should batch update CIDs", async function () {
            await registry.batchUpdateRootCIDs(
                "orders",
                ["", "o_totalprice"],
                ["QmRoot2", "QmAttr2"]
            );
            const [rootCID] = await registry.getTableMeta("orders");
            expect(rootCID).to.equal("QmRoot2");
            const attrCID = await registry.getAttrRootCID("orders", "o_totalprice");
            expect(attrCID).to.equal("QmAttr2");
        });

        it("should reject updates from non-owner", async function () {
            await expect(
                registry.connect(user1).updateRootCID("orders", "", "QmHack")
            ).to.be.revertedWith("Not table owner");
        });
    });

    describe("Access Control", function () {
        beforeEach(async function () {
            await registry.registerTable("patients", "QmCID", "schema", []);
        });

        it("should grant access with predicate", async function () {
            await registry.grantAccess(
                "patients",
                user1.address,
                "HospitalID = 'A'"
            );
            const preds = await registry.getAccessPolicies("patients", user1.address);
            expect(preds.length).to.equal(1);
            expect(preds[0]).to.equal("HospitalID = 'A'");
        });

        it("should support multiple policies per wallet", async function () {
            await registry.grantAccess("patients", user1.address, "HospitalID = 'A'");
            await registry.grantAccess("patients", user1.address, "Age > 18");
            const preds = await registry.getAccessPolicies("patients", user1.address);
            expect(preds.length).to.equal(2);
        });

        it("should revoke access", async function () {
            await registry.grantAccess("patients", user1.address, "HospitalID = 'A'");
            await registry.revokeAccess("patients", user1.address);
            const hasAcc = await registry.hasAccess("patients", user1.address);
            expect(hasAcc).to.equal(false);
        });

        it("should return empty for unauthorized wallet", async function () {
            const preds = await registry.getAccessPolicies("patients", user2.address);
            expect(preds.length).to.equal(0);
        });
    });
});
