// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/**
 * @title TableRegistry
 * @notice On-chain metadata registry for SieveDB.
 *         Stores table schemas, Merkle DAG root CIDs, and predicate-based access policies.
 */
contract TableRegistry {
    struct TableMeta {
        string rootCID;
        string schema;           // DDL string
        string[] partitionAttrs;
        address owner;
        bool exists;
    }

    struct AccessPolicy {
        address wallet;
        string predicateSQL;     // e.g., "HospitalID = 'A'"
        bool active;
    }

    // tableName => TableMeta
    mapping(string => TableMeta) private tables;
    // tableName => list of access policies
    mapping(string => AccessPolicy[]) private policies;
    // tableName => attrKey => root CID (per-attribute DAG roots)
    mapping(string => mapping(string => string)) private attrRootCIDs;

    string[] private tableNames;

    event TableRegistered(string tableName, string rootCID, address owner);
    event RootCIDUpdated(string tableName, string attrKey, string newCID);
    event AccessGranted(string tableName, address wallet, string predicateSQL);
    event AccessRevoked(string tableName, address wallet);

    modifier onlyTableOwner(string memory tableName) {
        require(tables[tableName].exists, "Table does not exist");
        require(tables[tableName].owner == msg.sender, "Not table owner");
        _;
    }

    /**
     * @notice Register a new table with its root CID, schema, and partition attributes.
     */
    function registerTable(
        string memory tableName,
        string memory rootCID,
        string memory schema,
        string[] memory partitionAttrs
    ) external {
        require(!tables[tableName].exists, "Table already exists");

        tables[tableName] = TableMeta({
            rootCID: rootCID,
            schema: schema,
            partitionAttrs: partitionAttrs,
            owner: msg.sender,
            exists: true
        });

        tableNames.push(tableName);
        emit TableRegistered(tableName, rootCID, msg.sender);
    }

    /**
     * @notice Update the root CID for a specific attribute key of a table.
     *         Used for batch CID updates after block reorganization.
     */
    function updateRootCID(
        string memory tableName,
        string memory attrKey,
        string memory newCID
    ) external onlyTableOwner(tableName) {
        attrRootCIDs[tableName][attrKey] = newCID;
        // Also update the main root CID if attrKey is empty (full table)
        if (bytes(attrKey).length == 0) {
            tables[tableName].rootCID = newCID;
        }
        emit RootCIDUpdated(tableName, attrKey, newCID);
    }

    /**
     * @notice Batch update multiple attribute root CIDs in a single transaction.
     */
    function batchUpdateRootCIDs(
        string memory tableName,
        string[] memory attrKeys,
        string[] memory newCIDs
    ) external onlyTableOwner(tableName) {
        require(attrKeys.length == newCIDs.length, "Array length mismatch");
        for (uint256 i = 0; i < attrKeys.length; i++) {
            attrRootCIDs[tableName][attrKeys[i]] = newCIDs[i];
            if (bytes(attrKeys[i]).length == 0) {
                tables[tableName].rootCID = newCIDs[i];
            }
            emit RootCIDUpdated(tableName, attrKeys[i], newCIDs[i]);
        }
    }

    /**
     * @notice Grant access to a wallet with a predicate-based policy.
     */
    function grantAccess(
        string memory tableName,
        address wallet,
        string memory predicateSQL
    ) external onlyTableOwner(tableName) {
        policies[tableName].push(AccessPolicy({
            wallet: wallet,
            predicateSQL: predicateSQL,
            active: true
        }));
        emit AccessGranted(tableName, wallet, predicateSQL);
    }

    /**
     * @notice Revoke all access policies for a wallet on a table.
     */
    function revokeAccess(
        string memory tableName,
        address wallet
    ) external onlyTableOwner(tableName) {
        AccessPolicy[] storage pols = policies[tableName];
        for (uint256 i = 0; i < pols.length; i++) {
            if (pols[i].wallet == wallet && pols[i].active) {
                pols[i].active = false;
            }
        }
        emit AccessRevoked(tableName, wallet);
    }

    // ─── View Functions (free calls) ───

    /**
     * @notice Get table metadata.
     */
    function getTableMeta(string memory tableName)
        external view
        returns (string memory rootCID, string memory schema, string[] memory partitionAttrs, address owner)
    {
        require(tables[tableName].exists, "Table does not exist");
        TableMeta storage t = tables[tableName];
        return (t.rootCID, t.schema, t.partitionAttrs, t.owner);
    }

    /**
     * @notice Get the root CID for a specific attribute key.
     */
    function getAttrRootCID(string memory tableName, string memory attrKey)
        external view
        returns (string memory)
    {
        return attrRootCIDs[tableName][attrKey];
    }

    /**
     * @notice Get all active access policies for a wallet on a table.
     */
    function getAccessPolicies(string memory tableName, address wallet)
        external view
        returns (string[] memory predicates)
    {
        AccessPolicy[] storage pols = policies[tableName];
        // Count active policies for this wallet
        uint256 count = 0;
        for (uint256 i = 0; i < pols.length; i++) {
            if (pols[i].wallet == wallet && pols[i].active) {
                count++;
            }
        }
        // Collect them
        predicates = new string[](count);
        uint256 idx = 0;
        for (uint256 i = 0; i < pols.length; i++) {
            if (pols[i].wallet == wallet && pols[i].active) {
                predicates[idx] = pols[i].predicateSQL;
                idx++;
            }
        }
        return predicates;
    }

    /**
     * @notice Check if a wallet has any active access to a table.
     */
    function hasAccess(string memory tableName, address wallet)
        external view
        returns (bool)
    {
        AccessPolicy[] storage pols = policies[tableName];
        for (uint256 i = 0; i < pols.length; i++) {
            if (pols[i].wallet == wallet && pols[i].active) {
                return true;
            }
        }
        return false;
    }

    /**
     * @notice Get all registered table names.
     */
    function getAllTables() external view returns (string[] memory) {
        return tableNames;
    }
}
