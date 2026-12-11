// DualSPHysics 5.4.355 CPU checks the PART for BoundNor before it loads
// Normals from PartExtra. Populate that array in a separate restart file
// using the saved fixed-wall normals and the PART's own particle IDs.
#include "JBinaryData.h"
#include <filesystem>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 4 || std::filesystem::exists(argv[3])) {
        std::cerr << "Usage: restore_channel_normals PartExtra.bi4 Part.bi4 NEW_PART.bi4\n";
        return 1;
    }
    JBinaryData extra, checkpoint;
    extra.LoadFile(argv[1]);
    checkpoint.LoadFile(argv[2]);
    auto* part = checkpoint.GetItem(size_t(0));
    auto* normals = extra.GetArray("Normals");
    auto* ids = part ? part->GetArray("Idp") : nullptr;
    if (!normals || !ids || part->GetArray("BoundNor") ||
        normals->GetType() != JBinaryDataDef::DatFloat3 || ids->GetType() != JBinaryDataDef::DatUint ||
        ids->GetCount() < normals->GetCount() || extra.GetvUint("CaseNfloat") != 0) {
        std::cerr << "Expected a fixed-wall checkpoint with separate saved normals\n";
        return 1;
    }
    const auto* by_id = static_cast<const tfloat3*>(normals->GetDataPointer());
    const auto* id = static_cast<const unsigned*>(ids->GetDataPointer());
    std::vector<tfloat3> by_row(normals->GetCount());
    for (size_t i = 0; i < by_row.size(); ++i) {
        if (id[i] >= by_row.size()) {
            std::cerr << "Expected boundary particles first in the PART\n";
            return 1;
        }
        by_row[i] = by_id[id[i]];
    }
    part->CreateArray("BoundNor", JBinaryDataDef::DatFloat3, by_row.size(), by_row.data(), false);
    checkpoint.SaveFile(argv[3]);
}
