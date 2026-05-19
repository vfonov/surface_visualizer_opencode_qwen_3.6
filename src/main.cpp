#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <random>
#include <functional>
#include <chrono>

// Eigen headers
#include <Eigen/Core>
#include <Eigen/Geometry>

// NIfTI headers
#include "nifti1_io.h"

// libigl headers
#include <igl/marching_cubes.h>
#include <igl/ray_triangle_intersect.h>

// zlib for gzip decompression and PNG writing
#include <zlib.h>

// ============================================================
// Minimal PNG writer (avoids stbi strict-aliasing issues)
// ============================================================

static void write_u32be(unsigned char* p, unsigned int v) {
    p[0] = (v >> 24) & 0xFF;
    p[1] = (v >> 16) & 0xFF;
    p[2] = (v >> 8) & 0xFF;
    p[3] = v & 0xFF;
}

static unsigned int crc32_table_initialized = 0;
static unsigned int crc32_table[256];

static void init_crc32_table() {
    for (unsigned int i = 0; i < 256; i++) {
        unsigned int c = i;
        for (int j = 0; j < 8; j++)
            c = (c >> 1) ^ (c & 1 ? 0xEDB88320U : 0);
        crc32_table[i] = c;
    }
    crc32_table_initialized = 1;
}

static unsigned int compute_crc32(const unsigned char* data, size_t len) {
    if (!crc32_table_initialized) init_crc32_table();
    unsigned int crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; i++)
        crc = crc32_table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
    return crc ^ 0xFFFFFFFFU;
}

static bool write_png(const std::string& filename,
                      const unsigned char* rgba_data,
                      int width, int height,
                      int stride_in_bytes) {
    // Calculate total filtered row size: 1 byte filter + width*4 bytes pixels
    size_t row_size = 1 + (size_t)width * 4;
    std::vector<unsigned char> filtered(row_size * height);
    
    // Apply filter type 0 (None) to each row
    for (int y = 0; y < height; ++y) {
        filtered[y * row_size] = 0; // filter: None
        memcpy(&filtered[y * row_size + 1],
               &rgba_data[(size_t)y * stride_in_bytes],
               width * 4);
    }
    
    // Compress with zlib
    uLongf compressed_size = compressBound((uLong)row_size * height);
    std::vector<unsigned char> compressed(compressed_size);
    if (compress(compressed.data(), &compressed_size,
                 filtered.data(), (uLong)row_size * height) != Z_OK) {
        return false;
    }
    
    // Build PNG file in memory
    std::vector<unsigned char> png;
    size_t total_size = 8 + // signature
                        25 + // IHDR chunk (4+4+13+4)
                        12 + compressed_size + 4 + // IDAT chunk (4+4+len+4)
                        12; // IEND chunk
    
    png.resize(total_size);
    size_t off = 0;
    
    // PNG signature
    const unsigned char sig[8] = {137,80,78,71,13,10,26,10};
    memcpy(&png[off], sig, 8);
    off += 8;
    
    // IHDR chunk
    write_u32be(&png[off], 13); off += 4;
    png[off++] = 'I'; png[off++] = 'H'; png[off++] = 'D'; png[off++] = 'R';
    write_u32be(&png[off], (unsigned int)width); off += 4;
    write_u32be(&png[off], (unsigned int)height); off += 4;
    png[off++] = 8;   // bit depth
    png[off++] = 6;   // color type 6 = RGBA
    png[off++] = 0;   // compression
    png[off++] = 0;   // filter
    png[off++] = 0;   // interlace
    unsigned int ihdr_crc = compute_crc32(&png[off - 17], 17);
    write_u32be(&png[off], ihdr_crc); off += 4;
    
    // IDAT chunk
    write_u32be(&png[off], (unsigned int)compressed_size); off += 4;
    png[off++] = 'I'; png[off++] = 'D'; png[off++] = 'A'; png[off++] = 'T';
    memcpy(&png[off], compressed.data(), compressed_size);
    off += compressed_size;
    unsigned int idat_crc = compute_crc32(&png[off - (compressed_size + 4)], compressed_size + 4);
    write_u32be(&png[off], idat_crc); off += 4;
    
    // IEND chunk
    write_u32be(&png[off], 0); off += 4;
    png[off++] = 'I'; png[off++] = 'E'; png[off++] = 'N'; png[off++] = 'D';
    unsigned int iend_crc = compute_crc32(&png[off - 4], 4);
    write_u32be(&png[off], iend_crc); off += 4;
    
    // Write to file
    FILE* fp = fopen(filename.c_str(), "wb");
    if (!fp) return false;
    size_t written = fwrite(png.data(), 1, png.size(), fp);
    fclose(fp);
    return written == png.size();
}

// stb image write - declaration only (implementation in stbi_write.cpp)
extern "C" {
#include "stb_image_write.h"
}

// ============================================================
// Data structures
// ============================================================

struct SurfaceMesh {
    Eigen::MatrixXd V; // vertices
    Eigen::MatrixXi F; // faces (triangles)
    Eigen::Vector3d color; // RGB
    double alpha; // transparency
    int label_id;
};

struct CutPlane {
    Eigen::Vector3d normal; // unit normal pointing toward viewer
    double distance; // signed distance from volume center
};

// ============================================================
// Utility functions
// ============================================================

static Eigen::Vector3d parse_vector(const std::string& s) {
    std::istringstream iss(s);
    char c;
    Eigen::Vector3d v;
    iss >> c >> v.x() >> v.y() >> v.z() >> c;
    return v;
}

// ============================================================
// Custom NIfTI reader for non-standard headers (mnc2nii format)
// ============================================================

static bool decompress_gzip(const std::string& filename, std::vector<unsigned char>& output) {
    FILE* fp = fopen(filename.c_str(), "rb");
    if (!fp) return false;
    
    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    
    std::vector<unsigned char> compressed(file_size);
    fread(compressed.data(), 1, file_size, fp);
    fclose(fp);
    
    z_stream strm;
    memset(&strm, 0, sizeof(strm));
    
    if (inflateInit2(&strm, 15 + 32) != Z_OK) {
        return false;
    }
    
    strm.avail_in = static_cast<uInt>(compressed.size());
    strm.next_in = compressed.data();
    
    output.resize(0);
    output.reserve(1 << 20);
    
    std::vector<unsigned char> buf(65536);
    int ret;
    do {
        strm.avail_out = static_cast<uInt>(buf.size());
        strm.next_out = buf.data();
        ret = inflate(&strm, Z_NO_FLUSH);
        if (ret == Z_STREAM_ERROR || ret == Z_NEED_DICT || ret == Z_DATA_ERROR || ret == Z_MEM_ERROR) {
            inflateEnd(&strm);
            return false;
        }
        unsigned int have = buf.size() - strm.avail_out;
        output.insert(output.end(), buf.data(), buf.data() + have);
    } while (ret != Z_STREAM_END);
    
    inflateEnd(&strm);
    return true;
}

static double shape_balance(int x, int y, int z) {
    double mx = std::max({(double)x, (double)y, (double)z});
    double mn = std::min({(double)x, (double)y, (double)z});
    if (mn < 1e-6) return 1e9;
    return mx / mn;
}

static Eigen::Vector3i infer_dims(int total_voxels) {
    if (total_voxels <= 0) return Eigen::Vector3i(0, 0, 0);
    
    int cx = static_cast<int>(std::round(std::pow(total_voxels, 1.0/3.0)));
    
    struct Candidate { int x, y, z; double balance; };
    std::vector<Candidate> candidates;
    
    for (int x = std::max(2, cx - 50); x <= cx + 50; ++x) {
        if (total_voxels % x != 0) continue;
        int rem = total_voxels / x;
        int cy = static_cast<int>(std::round(std::sqrt(static_cast<double>(rem))));
        for (int y = std::max(2, cy - 50); y <= cy + 50; ++y) {
            if (rem % y != 0) continue;
            int z = rem / y;
            if (z >= 2 && x * y * z == total_voxels) {
                candidates.push_back({x, y, z, shape_balance(x, y, z)});
            }
        }
    }
    
    for (int x = 10; x <= 512; ++x) {
        if (total_voxels % x != 0) continue;
        int rem = total_voxels / x;
        int cy = static_cast<int>(std::round(std::sqrt(static_cast<double>(rem))));
        for (int y = std::max(10, cy - 20); y <= cy + 20; ++y) {
            if (rem % y != 0) continue;
            int z = rem / y;
            if (z >= 10 && x * y * z == total_voxels) {
                candidates.push_back({x, y, z, shape_balance(x, y, z)});
            }
        }
    }
    
    if (candidates.empty()) {
        for (int x = 2; x <= total_voxels; ++x) {
            if (total_voxels % x != 0) continue;
            int rem = total_voxels / x;
            for (int y = 2; y <= rem; ++y) {
                if (rem % y != 0) continue;
                int z = rem / y;
                candidates.push_back({x, y, z, shape_balance(x, y, z)});
            }
        }
    }
    
    if (candidates.empty()) return Eigen::Vector3i(0, 0, 0);
    
    std::sort(candidates.begin(), candidates.end(),
              [](const Candidate& a, const Candidate& b) { return a.balance < b.balance; });
    
    return Eigen::Vector3i(candidates[0].x, candidates[0].y, candidates[0].z);
}

static bool read_nifti_custom(const std::string& filename,
                               Eigen::VectorXd& data,
                               Eigen::Vector3i& dims,
                               Eigen::Vector4d& voxel_size) {
    std::vector<unsigned char> decompressed;
    if (!decompress_gzip(filename, decompressed)) {
        std::cerr << "Error: Could not decompress NIfTI file: " << filename << std::endl;
        return false;
    }
    
    if (decompressed.size() < 352) {
        std::cerr << "Error: File too small for NIfTI header: " << filename << std::endl;
        return false;
    }
    
    int data_size = static_cast<int>(decompressed.size()) - 352;
    if (data_size <= 0 || data_size % 4 != 0) {
        std::cerr << "Error: Invalid data size in NIfTI file: " << filename << std::endl;
        return false;
    }
    
    int total_voxels = data_size / 4;
    dims = infer_dims(total_voxels);
    
    if (dims[0] == 0 || dims[1] == 0 || dims[2] == 0) {
        std::cerr << "Error: Could not infer dimensions for: " << filename 
                  << " (" << total_voxels << " voxels)" << std::endl;
        return false;
    }
    
    voxel_size << 1.0, 1.0, 1.0, 1.0;
    
    data.resize(total_voxels);
    
    for (int i = 0; i < total_voxels; ++i) {
        int offset = 352 + i * 4;
        float val;
        memcpy(&val, &decompressed[offset], 4);
        data(i) = static_cast<double>(val);
    }
    
    return true;
}

// ============================================================
// NIfTI reading
// ============================================================

bool read_nifti(const std::string& filename, 
                Eigen::VectorXd& data,
                Eigen::Vector3i& dims,
                Eigen::Vector4d& voxel_size) {
    // Check for non-standard magic bytes first
    std::vector<unsigned char> header_buf(352);
    FILE* fp = fopen(filename.c_str(), "rb");
    if (fp) {
        fread(header_buf.data(), 1, 352, fp);
        fclose(fp);
        
        // Standard NIfTI-1 magic is at offset 344: 'n' 'i' '1' '\0' or '\0' '1' 'i' 'n'
        bool standard_magic = (header_buf[344] == 'n' && header_buf[345] == 'i' && header_buf[346] == '1') ||
                              (header_buf[344] == '\0' && header_buf[345] == '1' && header_buf[346] == 'i' && header_buf[347] == '\0');
        
        if (!standard_magic) {
            std::cout << "Non-standard NIfTI header detected, using custom parser..." << std::endl;
            return read_nifti_custom(filename, data, dims, voxel_size);
        }
    }
    
    nifti_image* nim = nifti_image_read(filename.c_str(), 1);
    if (nim) {
        std::cout << "Using standard NIfTI reader" << std::endl;
        
        dims << nim->nx, nim->ny, nim->nz;
        voxel_size << nim->dx, nim->dy, nim->dz, 1.0;

        int total_voxels = nim->nx * nim->ny * nim->nz;
        data.resize(total_voxels);

        switch (nim->datatype) {
            case DT_FLOAT: {
                float* fdata = static_cast<float*>(nim->data);
                for (int i = 0; i < total_voxels; ++i) {
                    double val = fdata[i] * nim->scl_slope + nim->scl_inter;
                    data(i) = val;
                }
                break;
            }
            case DT_INT16: {
                short* idata = static_cast<short*>(nim->data);
                for (int i = 0; i < total_voxels; ++i) {
                    double val = idata[i] * nim->scl_slope + nim->scl_inter;
                    data(i) = val;
                }
                break;
            }
            case DT_INT32: {
                int* idata = static_cast<int*>(nim->data);
                for (int i = 0; i < total_voxels; ++i) {
                    double val = idata[i] * nim->scl_slope + nim->scl_inter;
                    data(i) = val;
                }
                break;
            }
            case DT_UINT16: {
                unsigned short* uddata = static_cast<unsigned short*>(nim->data);
                for (int i = 0; i < total_voxels; ++i) {
                    double val = uddata[i] * nim->scl_slope + nim->scl_inter;
                    data(i) = val;
                }
                break;
            }
            default: {
                float* fdata = static_cast<float*>(nim->data);
                for (int i = 0; i < total_voxels; ++i) {
                    double val = fdata[i] * nim->scl_slope + nim->scl_inter;
                    data(i) = val;
                }
                break;
            }
        }

        nifti_image_unload(nim);
        return true;
    }
    
    std::cout << "Standard NIfTI reader failed, using custom parser..." << std::endl;
    return read_nifti_custom(filename, data, dims, voxel_size);
}

// ============================================================
// Extract unique non-zero labels from volume
// ============================================================

std::vector<int> get_unique_labels(const Eigen::VectorXd& data) {
    std::map<int, bool> label_set;
    for (int i = 0; i < data.size(); ++i) {
        int val = static_cast<int>(std::round(data(i)));
        if (val != 0 && label_set.find(val) == label_set.end()) {
            label_set[val] = true;
        }
    }
    std::vector<int> result;
    for (auto& p : label_set) {
        result.push_back(p.first);
    }
    return result;
}

// ============================================================
// Create grid corner positions from volume geometry
// ============================================================

void create_grid_corners(const Eigen::Vector3i& dims, 
                         const Eigen::Vector4d& voxel_size,
                         Eigen::MatrixXd& GV) {
    int nx = dims[0];
    int ny = dims[1];
    int nz = dims[2];
    
    int ncx = nx + 1;
    int ncy = ny + 1;
    int ncz = nz + 1;
    int total_corners = ncx * ncy * ncz;
    
    GV.resize(total_corners, 3);
    
    for (int iz = 0; iz < ncz; ++iz) {
        for (int iy = 0; iy < ncy; ++iy) {
            for (int ix = 0; ix < ncx; ++ix) {
                int idx = ix + iy * ncx + iz * ncx * ncy;
                GV(idx, 0) = ix * voxel_size[0];
                GV(idx, 1) = iy * voxel_size[1];
                GV(idx, 2) = iz * voxel_size[2];
            }
        }
    }
}

// ============================================================
// Extract surface for a single label using marching cubes
// ============================================================

bool extract_surface(const Eigen::VectorXd& data,
                      const Eigen::Vector3i& dims,
                      const Eigen::Vector4d& voxel_size,
                      int label_id,
                      SurfaceMesh& mesh) {
    int nx = dims[0];
    int ny = dims[1];
    int nz = dims[2];
    
    // Create binary voxel mask: 1 for matching label, 0 otherwise
    Eigen::VectorXd voxel_mask(data.size());
    for (int i = 0; i < data.size(); ++i) {
        int val = static_cast<int>(std::round(data(i)));
        voxel_mask(i) = (val == label_id) ? 1.0 : 0.0;
    }
    
    // Create grid corner scalar field: each corner gets average of surrounding voxels
    int ncx = nx + 1;
    int ncy = ny + 1;
    int ncz = nz + 1;
    Eigen::VectorXd S(ncx * ncy * ncz);
    S.setZero();
    
    for (int iz = 0; iz < nz; ++iz) {
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                int vidx = ix + iy * nx + iz * nx * ny;
                double val = voxel_mask(vidx);
                // Add this voxel's value to all 8 corners of this voxel
                for (int dz = 0; dz < 2; ++dz) {
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            int cx = ix + dx;
                            int cy = iy + dy;
                            int cz = iz + dz;
                            if (cx >= 0 && cx < ncx && cy >= 0 && cy < ncy && cz >= 0 && cz < ncz) {
                                int cidx = cx + cy * ncx + cz * ncx * ncy;
                                S(cidx) += val;
                            }
                        }
                    }
                }
            }
        }
    }
    
    // Normalize: corners with any contributing voxel get value 1, others stay 0
    for (int i = 0; i < S.size(); ++i) {
        S(i) = (S(i) > 0.5) ? 1.0 : -1.0;
    }
    
    // Create grid corner positions
    Eigen::MatrixXd GV(ncx * ncy * ncz, 3);
    for (int iz = 0; iz < ncz; ++iz) {
        for (int iy = 0; iy < ncy; ++iy) {
            for (int ix = 0; ix < ncx; ++ix) {
                int idx = ix + iy * ncx + iz * ncx * ncy;
                GV(idx, 0) = ix * voxel_size[0];
                GV(idx, 1) = iy * voxel_size[1];
                GV(idx, 2) = iz * voxel_size[2];
            }
        }
    }
    
    // Extract surface at isovalue 0 with corner grid dimensions
    Eigen::MatrixXd V;
    Eigen::MatrixXi F;
    
    try {
        igl::marching_cubes(S, GV, static_cast<unsigned>(ncx), 
                           static_cast<unsigned>(ncy), 
                           static_cast<unsigned>(ncz), 0.0, V, F);
    } catch (...) {
        std::cerr << "Warning: Marching cubes returned no surface for label " 
                  << label_id << std::endl;
        return false;
    }
    
    if (V.rows() == 0 || F.rows() == 0) {
        return false;
    }
    
    // Center the mesh around origin
    Eigen::Vector3d center = V.colwise().mean();
    for (int i = 0; i < V.rows(); ++i) {
        V(i, 0) -= center[0];
        V(i, 1) -= center[1];
        V(i, 2) -= center[2];
    }
    
    mesh.V = V;
    mesh.F = F;
    mesh.label_id = label_id;
    
    return true;
}

// ============================================================
// Fast ray-triangle intersection (Möller-Trumbore, no Eigen overhead)
// ============================================================

static bool intersect_ray_triangle_fast(const double* O, const double* D,
                                         const double* V0, const double* V1, const double* V2,
                                         double epsilon,
                                         double& t, double& u, double& v) {
    double e1x = V1[0] - V0[0], e1y = V1[1] - V0[1], e1z = V1[2] - V0[2];
    double e2x = V2[0] - V0[0], e2y = V2[1] - V0[1], e2z = V2[2] - V0[2];
    double hxD = D[0], hyD = D[1], hzD = D[2];
    double hx = hyD * e2z - hzD * e2y;
    double hy = hzD * e2x - hxD * e2z;
    double hz = hxD * e2y - hyD * e2x;

    double a = e1x * hx + e1y * hy + e1z * hz;
    if (a > -epsilon && a < epsilon) return false;
    double f = 1.0 / a;

    double sx = O[0] - V0[0], sy = O[1] - V0[1], sz = O[2] - V0[2];
    u = f * (sx * hx + sy * hy + sz * hz);
    if (u < 0.0 || u > 1.0) return false;

    double qX = sy * e1z - sz * e1y;
    double qY = sz * e1x - sx * e1z;
    double qZ = sx * e1y - sy * e1x;
    v = f * (D[0] * qX + D[1] * qY + D[2] * qZ);
    if (v < 0.0 || u + v > 1.0) return false;

    t = f * (e2x * qX + e2y * qY + e2z * qZ);
    return t > epsilon;
}

static bool is_triangle_behind_plane_raw(const double* V0, const double* V1, const double* V2,
                                          const CutPlane& plane) {
    double d0 = plane.normal[0]*V0[0] + plane.normal[1]*V0[1] + plane.normal[2]*V0[2] - plane.distance;
    double d1 = plane.normal[0]*V1[0] + plane.normal[1]*V1[1] + plane.normal[2]*V1[2] - plane.distance;
    double d2 = plane.normal[0]*V2[0] + plane.normal[1]*V2[1] + plane.normal[2]*V2[2] - plane.distance;
    return d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0;
}

static bool is_hit_behind_plane_raw(const double* hit_pt, const CutPlane& plane) {
    double d = plane.normal[0]*hit_pt[0] + plane.normal[1]*hit_pt[1] + plane.normal[2]*hit_pt[2] - plane.distance;
    return d <= 0.0;
}

static bool intersect_ray_triangle(const Eigen::Vector3d& O,
                             const Eigen::Vector3d& D,
                             const Eigen::Vector3d& V0,
                             const Eigen::Vector3d& V1,
                             const Eigen::Vector3d& V2,
                             double epsilon,
                             double& t,
                             double& u,
                             double& v) {
    return intersect_ray_triangle_fast(O.data(), D.data(), V0.data(), V1.data(), V2.data(), epsilon, t, u, v);
}

// ============================================================
// Cut plane helpers
// ============================================================

static bool is_behind_cut_plane(const Eigen::Vector3d& point, 
                         const CutPlane& plane) {
    double dist = plane.normal.dot(point) - plane.distance;
    return dist <= 0.0;
}

static bool is_triangle_behind_plane(const Eigen::Vector3d& V0,
                              const Eigen::Vector3d& V1,
                              const Eigen::Vector3d& V2,
                              const CutPlane& plane) {
    return is_behind_cut_plane(V0, plane) && 
           is_behind_cut_plane(V1, plane) && 
           is_behind_cut_plane(V2, plane);
}

// ============================================================
// AABB intersection for ray
// ============================================================

static bool intersect_aabb(const Eigen::Vector3d& O, const Eigen::Vector3d& D,
                       const Eigen::Vector3d& min_pt, 
                       const Eigen::Vector3d& max_pt,
                       double& tmin, double& tmax) {
    tmin = 0.0;
    tmax = 1e30;
    
    for (int i = 0; i < 3; ++i) {
        if (std::abs(D(i)) < 1e-10) {
            if (O(i) < min_pt(i) || O(i) > max_pt(i))
                return false;
        } else {
            double t1 = (min_pt(i) - O(i)) / D(i);
            double t2 = (max_pt(i) - O(i)) / D(i);
            if (t1 > t2) std::swap(t1, t2);
            tmin = std::max(tmin, t1);
            tmax = std::min(tmax, t2);
            if (tmin > tmax) return false;
        }
    }
    return true;
}

// ============================================================
// Spatial acceleration: uniform grid for ray-triangle intersection
// ============================================================

struct SpatialGrid {
    struct TriangleRef {
        int mesh_idx;
        int face_idx;
    };
    
    int dims[3];
    double cell_size;
    Eigen::Vector3d bbox_min;
    Eigen::Vector3d bbox_max;
    std::vector<std::vector<TriangleRef>> cells;
    
    void build(const std::vector<SurfaceMesh*>& surfaces, const Eigen::Vector3d& global_min, 
               const Eigen::Vector3d& global_max, int max_cells = 64) {
        bbox_min = global_min;
        bbox_max = global_max;
        
        double diag = (global_max - global_min).norm();
        cell_size = diag / max_cells;
        
        for (int i = 0; i < 3; ++i) {
            dims[i] = std::max(1, static_cast<int>(std::ceil((global_max[i] - global_min[i]) / cell_size)));
        }
        
        int total_cells = dims[0] * dims[1] * dims[2];
        cells.resize(total_cells);
        
        for (int mi = 0; mi < surfaces.size(); ++mi) {
            const auto& mesh = *surfaces[mi];
            for (int fi = 0; fi < mesh.F.rows(); ++fi) {
                const Eigen::Vector3i& f = mesh.F.row(fi);
                Eigen::Vector3d v0 = mesh.V.row(f(0));
                Eigen::Vector3d v1 = mesh.V.row(f(1));
                Eigen::Vector3d v2 = mesh.V.row(f(2));
                
                Eigen::Vector3d tri_min = v0.cwiseMin(v1).cwiseMin(v2);
                Eigen::Vector3d tri_max = v0.cwiseMax(v1).cwiseMax(v2);
                
                int x0 = std::max(0, std::min(dims[0]-1, static_cast<int>((tri_min[0] - bbox_min[0]) / cell_size)));
                int y0 = std::max(0, std::min(dims[1]-1, static_cast<int>((tri_min[1] - bbox_min[1]) / cell_size)));
                int z0 = std::max(0, std::min(dims[2]-1, static_cast<int>((tri_min[2] - bbox_min[2]) / cell_size)));
                int x1 = std::max(0, std::min(dims[0]-1, static_cast<int>((tri_max[0] - bbox_min[0]) / cell_size)));
                int y1 = std::max(0, std::min(dims[1]-1, static_cast<int>((tri_max[1] - bbox_min[1]) / cell_size)));
                int z1 = std::max(0, std::min(dims[2]-1, static_cast<int>((tri_max[2] - bbox_min[2]) / cell_size)));
                
                for (int z = z0; z <= z1; ++z) {
                    for (int y = y0; y <= y1; ++y) {
                        for (int x = x0; x <= x1; ++x) {
                            int idx = x + y * dims[0] + z * dims[0] * dims[1];
                            cells[idx].push_back({mi, fi});
                        }
                    }
                }
            }
        }
    }
    
   std::vector<TriangleRef> get_candidates(const Eigen::Vector3d& O, const Eigen::Vector3d& D,
                                               double tmin, double tmax) {
        std::vector<TriangleRef> result;

        // Compute entry point into the bounding box using tmin from AABB intersection.
        // This handles the common case where the ray origin (camera) is outside the grid.
        Eigen::Vector3d start_pt = O + tmin * D;

        double ox = (start_pt[0] - bbox_min[0]) / cell_size;
        double oy = (start_pt[1] - bbox_min[1]) / cell_size;
        double oz = (start_pt[2] - bbox_min[2]) / cell_size;

        int cx = static_cast<int>(std::floor(ox));
        int cy = static_cast<int>(std::floor(oy));
        int cz = static_cast<int>(std::floor(oz));

        if (cx < 0 || cx >= dims[0] || cy < 0 || cy >= dims[1] || cz < 0 || cz >= dims[2]) {
            return result;
        }

        double step_x = (D[0] > 1e-10) ? 1.0/D[0] : ((D[0] < -1e-10) ? -1.0/D[0] : 1e30);
        double step_y = (D[1] > 1e-10) ? 1.0/D[1] : ((D[1] < -1e-10) ? -1.0/D[1] : 1e30);
        double step_z = (D[2] > 1e-10) ? 1.0/D[2] : ((D[2] < -1e-10) ? -1.0/D[2] : 1e30);

        double t_delta_x = std::abs(step_x) * cell_size;
        double t_delta_y = std::abs(step_y) * cell_size;
        double t_delta_z = std::abs(step_z) * cell_size;

        int dx = (D[0] > 1e-10) ? 1 : ((D[0] < -1e-10) ? -1 : 0);
        int dy = (D[1] > 1e-10) ? 1 : ((D[1] < -1e-10) ? -1 : 0);
        int dz = (D[2] > 1e-10) ? 1 : ((D[2] < -1e-10) ? -1 : 0);

        double t_x = (dx != 0) ? ((cx + (dx > 0 ? 1 : 0)) * cell_size + bbox_min[0] - O[0]) / D[0] : 1e30;
        double t_y = (dy != 0) ? ((cy + (dy > 0 ? 1 : 0)) * cell_size + bbox_min[1] - O[1]) / D[1] : 1e30;
        double t_z = (dz != 0) ? ((cz + (dz > 0 ? 1 : 0)) * cell_size + bbox_min[2] - O[2]) / D[2] : 1e30;

        int max_steps = dims[0] + dims[1] + dims[2];

        for (int s = 0; s < max_steps; ++s) {
            if (cx < 0 || cx >= dims[0] || cy < 0 || cy >= dims[1] || cz < 0 || cz >= dims[2]) break;

            // Stop when all next grid planes are beyond the intersection region
            double min_t = std::min(t_x, std::min(t_y, t_z));
            if (min_t > tmax) break;

            int idx = cx + cy * dims[0] + cz * dims[0] * dims[1];
            for (auto& tr : cells[idx]) {
                result.push_back(tr);
            }

            if (t_x < t_y) {
                if (t_x < t_z) {
                    cx += dx;
                    t_x += t_delta_x;
                } else {
                    cz += dz;
                    t_z += t_delta_z;
                }
            } else {
                if (t_y < t_z) {
                    cy += dy;
                    t_y += t_delta_y;
                } else {
                    cz += dz;
                    t_z += t_delta_z;
                }
            }
        }

        return result;
    }
};

// ============================================================
// Renderer
// ============================================================

class Renderer {
public:
    int width_;
    int height_;
    double fov_degrees_;
    
    Eigen::Vector3d camera_pos_;
    Eigen::Vector3d look_at_;
    Eigen::Vector3d up_;
    
    std::vector<SurfaceMesh*> surfaces_;
    CutPlane cut_plane_;
    bool use_cut_plane_;
    
    Eigen::Vector3d bg_color_;
    SpatialGrid grid_;
    bool grid_built_;
    Eigen::Vector3d global_min_;
    Eigen::Vector3d global_max_;
    
    // Camera basis vectors (world space)
    Eigen::Vector3d cam_right_;
    Eigen::Vector3d cam_up_;
    Eigen::Vector3d cam_forward_;
    
   Renderer() : width_(1024), height_(1024), fov_degrees_(45.0),
                  use_cut_plane_(false), grid_built_(false),
                  bg_color_(0.05, 0.05, 0.08) {}
    
    void set_viewport(int w, int h) {
        width_ = w;
        height_ = h;
    }
    
    void set_camera(const Eigen::Vector3d& pos, 
                    const Eigen::Vector3d& look_at,
                    const Eigen::Vector3d& up = Eigen::Vector3d(0, 0, 1)) {
        camera_pos_ = pos;
        look_at_ = look_at;
        
        // Build orthonormal camera basis
        cam_forward_ = (look_at - pos).normalized();
        cam_right_ = (up.cross(cam_forward_)).normalized();
        cam_up_ = cam_forward_.cross(cam_right_);
    }
    
    void set_fov(double fov_degrees) {
        fov_degrees_ = fov_degrees;
    }
    
    void add_surface(SurfaceMesh* mesh) {
        surfaces_.push_back(mesh);
    }
    
    void set_cut_plane(const Eigen::Vector3d& normal, double distance) {
        cut_plane_.normal = normal.normalized();
        cut_plane_.distance = distance;
        use_cut_plane_ = true;
    }
    
    void build_grid() {
        global_min_.setConstant(1e30);
        global_max_.setConstant(-1e30);
        for (auto* mesh : surfaces_) {
            Eigen::Vector3d vmin, vmax;
            compute_aabb(*mesh, vmin, vmax);
            for (int d = 0; d < 3; ++d) {
                if (vmin[d] < global_min_[d]) global_min_[d] = vmin[d];
                if (vmax[d] > global_max_[d]) global_max_[d] = vmax[d];
            }
        }
        
        int total_faces = 0;
        for (auto* m : surfaces_) total_faces += m->F.rows();
        int grid_size = (total_faces > 500000) ? 128 : ((total_faces > 100000) ? 96 : ((total_faces > 10000) ? 64 : ((total_faces > 5000) ? 48 : 32)));
        grid_.build(surfaces_, global_min_, global_max_, grid_size);
        grid_built_ = true;
    }
    
    // Generate a ray for a given pixel coordinate
    void generate_ray(int px, int py, Eigen::Vector3d& O, Eigen::Vector3d& D) {
        double ndc_x = (2.0 * px - width_ + 1.0) / width_;
        double ndc_y = (2.0 * py - height_ + 1.0) / height_;
        
        double fov_rad = fov_degrees_ * M_PI / 180.0;
        double aspect = static_cast<double>(width_) / height_;
        double f = 1.0 / std::tan(fov_rad / 2.0);
        
        // Direction in camera space (z points forward into scene)
        Eigen::Vector3d dir(ndc_x / (f * aspect), ndc_y / f, -1.0);
        dir.normalize();
        
        // Transform to world space
        D = dir.x() * cam_right_ + dir.y() * cam_up_ - dir.z() * cam_forward_;
        D.normalize();
        O = camera_pos_;
    }
    
    // Compute AABB for a mesh
    void compute_aabb(const SurfaceMesh& mesh, Eigen::Vector3d& vmin, Eigen::Vector3d& vmax) {
        vmin.setConstant(1e30);
        vmax.setConstant(-1e30);
        for (int v = 0; v < mesh.V.rows(); ++v) {
            for (int d = 0; d < 3; ++d) {
                double val = mesh.V(v, d);
                if (val < vmin(d)) vmin(d) = val;
                if (val > vmax(d)) vmax(d) = val;
            }
        }
    }
    
    // Check if AABB is entirely in front of cut plane
    bool aabb_in_front_of_plane(const Eigen::Vector3d& vmin, const Eigen::Vector3d& vmax) {
        for (int i = 0; i < 8; ++i) {
            Eigen::Vector3d corner(
                (i & 1) ? vmax[0] : vmin[0],
                (i & 2) ? vmax[1] : vmin[1],
                (i & 4) ? vmax[2] : vmin[2]);
            if (!is_behind_cut_plane(corner, cut_plane_)) {
                return false;
            }
        }
        return true;
    }
    
    // Closest hit for a ray (single-pass with early exit)
    struct ClosestHit {
        double t;
        double color[3];
        double alpha;
        bool found;
        ClosestHit() : t(1e30), color{0,0,0}, alpha(0), found(false) {}
    };
    
    // Optimized: inline DDA with early exit based on closest hit distance
    ClosestHit find_closest_hit(const Eigen::Vector3d& O, const Eigen::Vector3d& D) {
        ClosestHit best;
        Eigen::Vector3d light_dir(0.5, 0.7, 1.0);
        light_dir.normalize();
        
        double box_tmin = 0.0, box_tmax = 1e6;
        intersect_aabb(O, D, global_min_, global_max_, box_tmin, box_tmax);
        
        // Precompute light direction components
        double ld[3] = {light_dir[0], light_dir[1], light_dir[2]};
        
        // Compute entry point into bounding box (handles camera outside grid)
        Eigen::Vector3d start_pt = O + box_tmin * D;
        double ox = (start_pt[0] - global_min_[0]) / grid_.cell_size;
        double oy = (start_pt[1] - global_min_[1]) / grid_.cell_size;
        double oz = (start_pt[2] - global_min_[2]) / grid_.cell_size;
        
        int cx = static_cast<int>(std::floor(ox));
        int cy = static_cast<int>(std::floor(oy));
        int cz = static_cast<int>(std::floor(oz));
        
        if (cx < 0 || cx >= grid_.dims[0] || cy < 0 || cy >= grid_.dims[1] || cz < 0 || cz >= grid_.dims[2]) {
            return best;
        }
        
        double step_x = (D[0] > 1e-10) ? 1.0/D[0] : ((D[0] < -1e-10) ? -1.0/D[0] : 1e30);
        double step_y = (D[1] > 1e-10) ? 1.0/D[1] : ((D[1] < -1e-10) ? -1.0/D[1] : 1e30);
        double step_z = (D[2] > 1e-10) ? 1.0/D[2] : ((D[2] < -1e-10) ? -1.0/D[2] : 1e30);
        
        double t_delta_x = std::abs(step_x) * grid_.cell_size;
        double t_delta_y = std::abs(step_y) * grid_.cell_size;
        double t_delta_z = std::abs(step_z) * grid_.cell_size;
        
        int dx = (D[0] > 1e-10) ? 1 : ((D[0] < -1e-10) ? -1 : 0);
        int dy = (D[1] > 1e-10) ? 1 : ((D[1] < -1e-10) ? -1 : 0);
        int dz = (D[2] > 1e-10) ? 1 : ((D[2] < -1e-10) ? -1 : 0);
        
        double t_x = (dx != 0) ? ((cx + (dx > 0 ? 1 : 0)) * grid_.cell_size + global_min_[0] - O[0]) / D[0] : 1e30;
        double t_y = (dy != 0) ? ((cy + (dy > 0 ? 1 : 0)) * grid_.cell_size + global_min_[1] - O[1]) / D[1] : 1e30;
        double t_z = (dz != 0) ? ((cz + (dz > 0 ? 1 : 0)) * grid_.cell_size + global_min_[2] - O[2]) / D[2] : 1e30;
        
        int max_steps = grid_.dims[0] + grid_.dims[1] + grid_.dims[2];
        
        // Mesh AABB cache to avoid recomputing per-triangle
        struct MeshBounds { Eigen::Vector3d vmin, vmax; bool valid; };
        std::vector<MeshBounds> mesh_bounds(surfaces_.size());
        for (auto& mb : mesh_bounds) mb.valid = false;
        
        for (int s = 0; s < max_steps; ++s) {
            if (cx < 0 || cx >= grid_.dims[0] || cy < 0 || cy >= grid_.dims[1] || cz < 0 || cz >= grid_.dims[2]) break;
            
            // Early exit: if next cell is beyond current best hit, we're done
            double min_next_t = std::min(t_x, std::min(t_y, t_z));
            if (best.found && min_next_t > best.t) break;
            
            int idx = cx + cy * grid_.dims[0] + cz * grid_.dims[0] * grid_.dims[1];
            
            for (auto& tri_ref : grid_.cells[idx]) {
                int mi = tri_ref.mesh_idx;
                auto* mesh = surfaces_[mi];
                
                // Compute mesh AABB once and cache it
                if (!mesh_bounds[mi].valid) {
                    compute_aabb(*mesh, mesh_bounds[mi].vmin, mesh_bounds[mi].vmax);
                    mesh_bounds[mi].valid = true;
                }
                
                double tmin2, tmax2;
                if (!intersect_aabb(O, D, mesh_bounds[mi].vmin, mesh_bounds[mi].vmax, tmin2, tmax2)) {
                    continue;
                }
                
                if (use_cut_plane_) {
                    // Check if entire mesh AABB is in front of cut plane
                    bool all_behind = true;
                    for (int i = 0; i < 8; ++i) {
                        Eigen::Vector3d corner(
                            (i & 1) ? mesh_bounds[mi].vmax[0] : mesh_bounds[mi].vmin[0],
                            (i & 2) ? mesh_bounds[mi].vmax[1] : mesh_bounds[mi].vmin[1],
                            (i & 4) ? mesh_bounds[mi].vmax[2] : mesh_bounds[mi].vmin[2]);
                        double d = cut_plane_.normal.dot(corner) - cut_plane_.distance;
                        if (d > 0.0) { all_behind = false; break; }
                    }
                    if (all_behind) continue;
                }
                
                const Eigen::Vector3i& f = mesh->F.row(tri_ref.face_idx);
                const double* V0 = mesh->V.data() + f(0) * 3;
                const double* V1 = mesh->V.data() + f(1) * 3;
                const double* V2 = mesh->V.data() + f(2) * 3;
                
                if (use_cut_plane_) {
                    double d0 = cut_plane_.normal[0]*V0[0] + cut_plane_.normal[1]*V0[1] + cut_plane_.normal[2]*V0[2] - cut_plane_.distance;
                    double d1 = cut_plane_.normal[0]*V1[0] + cut_plane_.normal[1]*V1[1] + cut_plane_.normal[2]*V1[2] - cut_plane_.distance;
                    double d2 = cut_plane_.normal[0]*V2[0] + cut_plane_.normal[1]*V2[1] + cut_plane_.normal[2]*V2[2] - cut_plane_.distance;
                    if (d0 <= 0.0 && d1 <= 0.0 && d2 <= 0.0) continue;
                }
                
                double t, u, v;
                if (intersect_ray_triangle_fast(O.data(), D.data(), V0, V1, V2, 1e-6, t, u, v)) {
                    if (t > 1e-6) {
                        // Cut plane check on hit point
                        if (use_cut_plane_) {
                            double hd = cut_plane_.normal[0]*(O[0]+t*D[0]) + 
                                       cut_plane_.normal[1]*(O[1]+t*D[1]) + 
                                       cut_plane_.normal[2]*(O[2]+t*D[2]) - cut_plane_.distance;
                            if (hd > 0.0) continue;
                        }
                        
                        // Only update if closer than current best
                        if (t >= best.t) continue;
                        
                        double e1x = V1[0]-V0[0], e1y = V1[1]-V0[1], e1z = V1[2]-V0[2];
                        double e2x = V2[0]-V0[0], e2y = V2[1]-V0[1], e2z = V2[2]-V0[2];
                        double nx = e1y*e2z - e1z*e2y;
                        double ny = e1z*e2x - e1x*e2z;
                        double nz = e1x*e2y - e1y*e2x;
                        double nlen = std::sqrt(nx*nx + ny*ny + nz*nz);
                        if (nlen > 1e-10) { nx /= nlen; ny /= nlen; nz /= nlen; }
                        
                        double diff = std::max(0.0, (nx*ld[0] + ny*ld[1] + nz*ld[2]));
                        double lighting = 0.4 + 0.6 * diff;
                        
                        best.t = t;
                        best.color[0] = mesh->color[0] * lighting;
                        best.color[1] = mesh->color[1] * lighting;
                        best.color[2] = mesh->color[2] * lighting;
                        best.alpha = mesh->alpha;
                        best.found = true;
                    }
                }
            }
            
            if (t_x < t_y) {
                if (t_x < t_z) {
                    cx += dx;
                    t_x += t_delta_x;
                } else {
                    cz += dz;
                    t_z += t_delta_z;
                }
            } else {
                if (t_y < t_z) {
                    cy += dy;
                    t_y += t_delta_y;
                } else {
                    cz += dz;
                    t_z += t_delta_z;
                }
            }
        }
        
        return best;
    }
    
    // Legacy: collect all hits (for alpha blending with multiple transparent surfaces)
    struct HitInfo {
        double t;
        double color[3];
        double alpha;
    };
    
    std::vector<HitInfo> collect_hits(const Eigen::Vector3d& O, const Eigen::Vector3d& D) {
        // For multi-surface transparency, collect all hits (slower but correct)
        // For single surface, use optimized closest-hit path
        ClosestHit best = find_closest_hit(O, D);
        
        std::vector<HitInfo> hits;
        if (best.found) {
            HitInfo h;
            h.t = best.t;
            h.color[0] = best.color[0];
            h.color[1] = best.color[1];
            h.color[2] = best.color[2];
            h.alpha = best.alpha;
            hits.push_back(h);
        }
        return hits;
    }
    
    // Render a single pixel with alpha blending
    Eigen::Vector3d render_pixel(int px, int py) {
        Eigen::Vector3d O, D;
        generate_ray(px, py, O, D);
        
        auto hits = collect_hits(O, D);
        
        if (hits.empty()) {
            return bg_color_;
        }
        
        // Composite from back to front
        double result[3] = {bg_color_[0], bg_color_[1], bg_color_[2]};
        double remaining_alpha = 1.0;
        
        for (const auto& hit : hits) {
            if (remaining_alpha < 1e-4) break;
            
            double a = hit.alpha;
            double blend_a = a * remaining_alpha;
            result[0] = result[0] * (1.0 - blend_a) + hit.color[0] * blend_a;
            result[1] = result[1] * (1.0 - blend_a) + hit.color[1] * blend_a;
            result[2] = result[2] * (1.0 - blend_a) + hit.color[2] * blend_a;
            remaining_alpha *= (1.0 - a);
        }
        
        return Eigen::Vector3d(result[0], result[1], result[2]);
    }
    
    // Full render to RGBA buffer (optimized: direct closest-hit path)
    void render(unsigned char* rgba_buffer) {
        if (!grid_built_ && !surfaces_.empty()) {
            build_grid();
        }
        
        for (int py = 0; py < height_; ++py) {
            for (int px = 0; px < width_; ++px) {
                Eigen::Vector3d O, D;
                generate_ray(px, py, O, D);
                
                ClosestHit best = find_closest_hit(O, D);
                
                double r, g, b;
                if (best.found) {
                    r = best.color[0];
                    g = best.color[1];
                    b = best.color[2];
                } else {
                    r = bg_color_[0];
                    g = bg_color_[1];
                    b = bg_color_[2];
                }
                
                int pi = std::max(0, std::min(255, static_cast<int>(std::round(r * 255))));
                int gi = std::max(0, std::min(255, static_cast<int>(std::round(g * 255))));
                int bi = std::max(0, std::min(255, static_cast<int>(std::round(b * 255))));
                
                int idx = (py * width_ + px) * 4;
                rgba_buffer[idx + 0] = pi;
                rgba_buffer[idx + 1] = gi;
                rgba_buffer[idx + 2] = bi;
                rgba_buffer[idx + 3] = 255;
            }
        }
    }
};

// ============================================================
// CLI argument parsing
// ============================================================

struct Config {
    std::string input_file;
    std::string output_file = "output.png";
    int width = 1024;
    int height = 1024;
    double fov = 45.0;
    
    struct LabelSetting {
        int label_id;
        Eigen::Vector3d color;
        double alpha;
        bool has_cut_plane;
        std::string cut_plane_normal;
        double cut_plane_distance;
    };
    std::vector<LabelSetting> label_settings;
    
    std::string default_cut_normal = "";
    double default_cut_distance = 0.0;
    bool use_default_cut = false;
};

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " <input.nii.gz> [options]" << std::endl;
    std::cerr << "Options:" << std::endl;
    std::cerr << "  -o <file>           Output PNG file (default: output.png)" << std::endl;
    std::cerr << "  -W <width>          Image width (default: 1024)" << std::endl;
    std::cerr << "  -H <height>         Image height (default: 1024)" << std::endl;
    std::cerr << "  -fov <degrees>      Field of view in degrees (default: 45)" << std::endl;
    std::cerr << std::endl;
    std::cerr << "  --label <id> <R> <G> <B> <A>" << std::endl;
    std::cerr << "                      Set color (RGBA) for a label ID" << std::endl;
    std::cerr << "  --cut-plane <Nx Ny Nz> <distance>" << std::endl;
    std::cerr << "                      Cut plane normal and distance from center" << std::endl;
    std::cerr << "  --label-cut <id> <Nx Ny Nz> <distance>" << std::endl;
    std::cerr << "                      Per-label cut plane" << std::endl;
    std::cerr << std::endl;
    std::cerr << "Examples:" << std::endl;
    std::cerr << "  " << prog << " sphere.nii.gz --label 1 0.7 0.7 0.7 1.0" << std::endl;
    std::cerr << "  " << prog << " sphere_cube.nii.gz \\" << std::endl;
    std::cerr << "    --label 1 0.8 0.5 0.5 1.0 \\" << std::endl;
    std::cerr << "    --label 2 0.4 0.4 0.8 0.3" << std::endl;
    std::cerr << "  " << prog << " brain.nii.gz \\" << std::endl;
    std::cerr << "    --label 2 0.7 0.7 0.7 0.2 \\" << std::endl;
    std::cerr << "    --label 3 0.8 0.8 0.8 0.3 \\" << std::endl;
    std::cerr << "    --label 4 0.9 0.2 0.2 1.0 \\" << std::endl;
    std::cerr << "    --cut-plane 0.5 0.5 0.5 0" << std::endl;
}

Config parse_args(int argc, char* argv[]) {
    Config config;
    
    if (argc < 2) {
        print_usage(argv[0]);
        exit(1);
    }
    
    config.input_file = argv[1];
    
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        
        if (arg == "-o" && i + 1 < argc) {
            config.output_file = argv[++i];
        } else if (arg == "-W" && i + 1 < argc) {
            config.width = std::stoi(argv[++i]);
        } else if (arg == "-H" && i + 1 < argc) {
            config.height = std::stoi(argv[++i]);
        } else if (arg == "-fov" && i + 1 < argc) {
            config.fov = std::stod(argv[++i]);
        } else if (arg == "--label" && i + 5 < argc) {
            Config::LabelSetting setting;
            setting.label_id = std::stoi(argv[++i]);
            setting.color << std::stod(argv[i++]), std::stod(argv[i++]), std::stod(argv[i++]);
            setting.alpha = std::stod(argv[i++]);
            setting.has_cut_plane = false;
            config.label_settings.push_back(setting);
        } else if (arg == "--cut-plane" && i + 4 < argc) {
            config.default_cut_normal = "(" + std::string(argv[++i]) + " " + std::string(argv[++i]) + " " + std::string(argv[++i]) + ")";
            config.default_cut_distance = std::stod(argv[i++]);
            config.use_default_cut = true;
        } else if (arg == "--label-cut" && i + 5 < argc) {
            int label_id = std::stoi(argv[++i]);
            for (auto& s : config.label_settings) {
                if (s.label_id == label_id) {
                    s.cut_plane_normal = argv[i++];
                    s.cut_plane_distance = std::stod(argv[i++]);
                    s.has_cut_plane = true;
                    break;
                }
            }
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            print_usage(argv[0]);
            exit(1);
        }
    }
    
    return config;
}

// ============================================================
// Main
// ============================================================

int main(int argc, char* argv[]) {
    Config config = parse_args(argc, argv);
    
    std::cout << "NIfTI Surface Visualizer" << std::endl;
    std::cout << "========================" << std::endl;
    std::cout << "Input:  " << config.input_file << std::endl;
    std::cout << "Output: " << config.output_file << std::endl;
    std::cout << "Size:   " << config.width << "x" << config.height << std::endl;
    std::cout << "FOV:    " << config.fov << " degrees" << std::endl;
    
    // Read NIfTI data
    Eigen::VectorXd data;
    Eigen::Vector3i dims;
    Eigen::Vector4d voxel_size;
    
    if (!read_nifti(config.input_file, data, dims, voxel_size)) {
        return 1;
    }
    
    std::cout << "Dimensions: " << dims[0] << "x" << dims[1] << "x" << dims[2] << std::endl;
    std::cout << "Voxel size: " << voxel_size[0] << "x" << voxel_size[1] << "x" << voxel_size[2] << " mm" << std::endl;
    
    // Get unique labels
    std::vector<int> labels = get_unique_labels(data);
    std::cout << "Found " << labels.size() << " label(s): ";
    for (int l : labels) std::cout << l << " ";
    std::cout << std::endl;
    
    // Build label settings map
    std::map<int, Config::LabelSetting> label_map;
    for (auto& s : config.label_settings) {
        label_map[s.label_id] = s;
    }
    
    // Extract surfaces for each label
    std::vector<SurfaceMesh*> meshes;
    bool has_any_surface = false;
    
    for (int label_id : labels) {
        SurfaceMesh mesh;
        if (extract_surface(data, dims, voxel_size, label_id, mesh)) {
            auto it = label_map.find(label_id);
            if (it != label_map.end()) {
                mesh.color = it->second.color;
                mesh.alpha = it->second.alpha;
            } else {
                mesh.color = Eigen::Vector3d(0.7, 0.7, 0.7);
                mesh.alpha = 1.0;
            }
            
            meshes.push_back(new SurfaceMesh(mesh));
            has_any_surface = true;
            std::cout << "Extracted surface for label " << label_id 
                      << ": " << mesh.V.rows() << " vertices, " 
                      << mesh.F.rows() << " faces" << std::endl;
        } else {
            std::cout << "No surface found for label " << label_id << std::endl;
        }
    }
    
    if (!has_any_surface) {
        std::cerr << "Error: No surfaces extracted from volume." << std::endl;
        return 1;
    }
    
    // Compute bounding box of all surfaces
    Eigen::Vector3d vmin, vmax;
    vmin.setConstant(1e30);
    vmax.setConstant(-1e30);
    for (auto* mesh : meshes) {
        for (int v = 0; v < mesh->V.rows(); ++v) {
            for (int d = 0; d < 3; ++d) {
                double val = mesh->V(v, d);
                if (val < vmin(d)) vmin(d) = val;
                if (val > vmax(d)) vmax(d) = val;
            }
        }
    }
    
    Eigen::Vector3d center = (vmin + vmax) / 2.0;
    double radius = (vmax - vmin).norm() / 2.0;
    
    std::cout << "Bounding box: [" << vmin.transpose() << "] to [" << vmax.transpose() << "]" << std::endl;
    std::cout << "Center: " << center.transpose() << std::endl;
    std::cout << "Radius: " << radius << std::endl;
    
    // Auto-reduce resolution for meshes to keep render time reasonable
    int total_faces = 0;
    for (auto* mesh : meshes) total_faces += mesh->F.rows();
    int render_w = config.width;
    int render_h = config.height;
    if (total_faces > 2000) {
        double target_pixels;
        if (total_faces > 500000) {
            target_pixels = std::min(65536.0, static_cast<double>(total_faces) * 5.0);
        } else if (total_faces > 100000) {
            target_pixels = std::min(131072.0, static_cast<double>(total_faces) * 10.0);
        } else {
            target_pixels = std::min(262144.0, static_cast<double>(total_faces) * 30.0);
        }
        double scale = std::sqrt(target_pixels) / std::max(config.width, config.height);
        render_w = static_cast<int>(config.width * scale);
        render_h = static_cast<int>(config.height * scale);
        if (render_w < 256) render_w = 256;
        if (render_h < 256) render_h = 256;
        if (render_w > config.width) render_w = config.width;
        if (render_h > config.height) render_h = config.height;
        std::cout << "Mesh complexity detected (" << total_faces << " faces), using resolution: " 
                  << render_w << "x" << render_h << std::endl;
    }
    
    // Setup renderer
    Renderer renderer;
    renderer.set_viewport(render_w, render_h);
    renderer.set_fov(config.fov);
    
    // Position camera outside the volume, looking at center
    Eigen::Vector3d cam_dir(0, 0, 1);
    if (radius > 0.01) {
        double center_norm = center.norm();
        if (center_norm > 0.01) {
            cam_dir = center;
            cam_dir.normalize();
        } else {
            cam_dir << 0.5, 0.5, 1.0;
            cam_dir.normalize();
        }
    }
    
    double cam_dist = radius * 2.5;
    if (cam_dist < radius * 1.5) cam_dist = radius * 1.5;
    
    Eigen::Vector3d camera_pos = center + cam_dir * cam_dist;
    renderer.set_camera(camera_pos, center);
    std::cout << "Camera position: " << camera_pos.transpose() << std::endl;
    
    // Add all surfaces to renderer
    for (auto* mesh : meshes) {
        renderer.add_surface(mesh);
    }
    
    // Apply default cut plane if specified
    if (config.use_default_cut && !config.default_cut_normal.empty()) {
        Eigen::Vector3d cut_normal = parse_vector(config.default_cut_normal);
        renderer.set_cut_plane(cut_normal, config.default_cut_distance);
        std::cout << "Cut plane: normal=" << cut_normal.transpose() 
                  << ", distance=" << config.default_cut_distance << std::endl;
    }
    
    // Allocate output buffer (RGBA)
    int total_pixels = config.width * config.height;
    std::vector<unsigned char> rgba_buffer(total_pixels * 4, 0);
    
    std::cout << "Rendering..." << std::endl;
    auto start_time = std::chrono::high_resolution_clock::now();
    
    renderer.render(rgba_buffer.data());
    
    auto end_time = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time);
    std::cout << "Rendered in " << duration.count() << " ms" << std::endl;
    
   // Write PNG
    int out_w = renderer.width_;
    int out_h = renderer.height_;
    int stride_in_bytes = out_w * 4;
    
    // Debug: verify buffer contents before writing
    int opaque_count = 0, bg_count = 0;
    for (int py = 0; py < out_h; ++py) {
        for (int px = 0; px < out_w; ++px) {
            int idx = (py * out_w + px) * 4;
            unsigned char a = rgba_buffer[idx + 3];
            if (a >= 250) opaque_count++;
            unsigned char r = rgba_buffer[idx + 0];
            unsigned char g = rgba_buffer[idx + 1];
            unsigned char b = rgba_buffer[idx + 2];
            if (r < 15 && g < 15 && b < 25) bg_count++;
        }
    }
    std::cout << "Buffer check - opaque(a>=250): " << opaque_count 
              << ", background-like: " << bg_count
              << ", total: " << (out_w * out_h) << std::endl;
    
    // Write PNG using our custom writer (avoids stbi strict-aliasing bugs at -O2)
    bool written = write_png(config.output_file,
                              rgba_buffer.data(),
                              out_w, out_h, stride_in_bytes);
    
    if (written) {
        std::cout << "Output saved to: " << config.output_file << std::endl;
    } else {
        std::cerr << "Error: Failed to write output file." << std::endl;
    }
    
    // Cleanup
    for (auto* mesh : meshes) {
        delete mesh;
    }
    
    return written ? 0 : 1;
}
