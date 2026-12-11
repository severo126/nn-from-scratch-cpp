#include "serialize.hpp"

#include "linear.hpp"
#include "regularization.hpp"

#include <cstdint>
#include <fstream>
#include <stdexcept>

namespace {

enum LayerTag : std::uint32_t {
    TAG_LINEAR    = 1,
    TAG_BATCHNORM = 2,
};

constexpr std::uint32_t MAGIC   = 0x314D4E4E;
constexpr std::uint32_t VERSION = 1;

constexpr std::uint32_t SCALER_MAGIC = 0x31534E4E;

template <typename T>
void write_pod(std::ostream& os, const T& value) {
    os.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
T read_pod(std::istream& is) {
    T value{};
    is.read(reinterpret_cast<char*>(&value), sizeof(T));
    if (!is) throw std::runtime_error("serialize: unexpected end of file");
    return value;
}

void write_doubles(std::ostream& os, const std::vector<double>& v) {
    os.write(reinterpret_cast<const char*>(v.data()),
             static_cast<std::streamsize>(v.size() * sizeof(double)));
}

void read_doubles(std::istream& is, std::vector<double>& v) {
    is.read(reinterpret_cast<char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(double)));
    if (!is) throw std::runtime_error("serialize: unexpected end of file");
}

void write_vector(std::ostream& os, const std::vector<double>& v) {
    write_pod<std::uint32_t>(os, static_cast<std::uint32_t>(v.size()));
    write_doubles(os, v);
}

std::vector<double> read_vector(std::istream& is) {
    const std::uint32_t n = read_pod<std::uint32_t>(is);
    std::vector<double> v(n);
    read_doubles(is, v);
    return v;
}

void save_linear(std::ostream& os, const Linear& fc) {
    write_pod<std::uint32_t>(os, TAG_LINEAR);
    write_pod<std::int32_t>(os, fc.in_features);
    write_pod<std::int32_t>(os, fc.out_features);

    for (const std::vector<double>& row : fc.W) write_doubles(os, row);
    write_doubles(os, fc.b);
}

void load_linear(std::istream& is, Linear& fc) {
    const std::int32_t in  = read_pod<std::int32_t>(is);
    const std::int32_t out = read_pod<std::int32_t>(is);
    if (in != fc.in_features || out != fc.out_features) {
        throw std::runtime_error(
            "serialize: Linear shape in file does not match the network");
    }

    for (std::vector<double>& row : fc.W) read_doubles(is, row);
    read_doubles(is, fc.b);
}

void save_batchnorm(std::ostream& os, const BatchNorm1d& bn) {
    write_pod<std::uint32_t>(os, TAG_BATCHNORM);
    write_pod<std::int32_t>(os, bn.dim);

    write_doubles(os, bn.gamma);
    write_doubles(os, bn.beta);
    write_doubles(os, bn.running_mean);
    write_doubles(os, bn.running_var);
}

void load_batchnorm(std::istream& is, BatchNorm1d& bn) {
    const std::int32_t dim = read_pod<std::int32_t>(is);
    if (dim != bn.dim) {
        throw std::runtime_error(
            "serialize: BatchNorm dim in file does not match the network");
    }

    read_doubles(is, bn.gamma);
    read_doubles(is, bn.beta);
    read_doubles(is, bn.running_mean);
    read_doubles(is, bn.running_var);
}

}  // namespace

void save_model(const Network& net, const std::string& path) {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("serialize: cannot open '" + path + "' for writing");

    std::uint32_t n_saved = 0;
    for (const Layer* layer : net.layers) {
        if (dynamic_cast<const Linear*>(layer))            ++n_saved;
        else if (dynamic_cast<const BatchNorm1d*>(layer))  ++n_saved;
    }

    write_pod(os, MAGIC);
    write_pod(os, VERSION);
    write_pod(os, n_saved);

    for (const Layer* layer : net.layers) {
        if (const Linear* fc = dynamic_cast<const Linear*>(layer)) {
            save_linear(os, *fc);
        } else if (const BatchNorm1d* bn = dynamic_cast<const BatchNorm1d*>(layer)) {
            save_batchnorm(os, *bn);
        }
    }

    if (!os) throw std::runtime_error("serialize: write failed for '" + path + "'");
}

void load_model(Network& net, const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("serialize: cannot open '" + path + "' for reading");

    const std::uint32_t magic = read_pod<std::uint32_t>(is);
    if (magic != MAGIC) throw std::runtime_error("serialize: bad magic (not a model file)");

    const std::uint32_t version = read_pod<std::uint32_t>(is);
    if (version != VERSION) throw std::runtime_error("serialize: unsupported model version");

    const std::uint32_t n_saved = read_pod<std::uint32_t>(is);

    std::uint32_t consumed = 0;
    for (Layer* layer : net.layers) {
        Linear*      fc = dynamic_cast<Linear*>(layer);
        BatchNorm1d* bn = dynamic_cast<BatchNorm1d*>(layer);
        if (!fc && !bn) continue;

        if (consumed >= n_saved) {
            throw std::runtime_error("serialize: file has fewer layers than the network");
        }

        const std::uint32_t tag = read_pod<std::uint32_t>(is);
        switch (tag) {
            case TAG_LINEAR:
                if (!fc) throw std::runtime_error("serialize: expected Linear, file says otherwise");
                load_linear(is, *fc);
                break;
            case TAG_BATCHNORM:
                if (!bn) throw std::runtime_error("serialize: expected BatchNorm, file says otherwise");
                load_batchnorm(is, *bn);
                break;
            default:
                throw std::runtime_error("serialize: unknown layer tag in file");
        }
        ++consumed;
    } 

    if (consumed != n_saved) {
        throw std::runtime_error("serialize: file has more layers than the network");
    }
}

void save_scaler(const StandardScaler& scaler, const std::string& path) {
    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("serialize: cannot open '" + path + "' for writing");

    write_pod(os, SCALER_MAGIC);
    write_pod(os, VERSION);

    write_vector(os, scaler.mean);
    write_vector(os, scaler.stddev);

    if (!os) throw std::runtime_error("serialize: write failed for '" + path + "'");
}

void load_scaler(StandardScaler& scaler, const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) throw std::runtime_error("serialize: cannot open '" + path + "' for reading");

    const std::uint32_t magic = read_pod<std::uint32_t>(is);
    if (magic != SCALER_MAGIC) throw std::runtime_error("serialize: bad magic (not a scaler file)");

    const std::uint32_t version = read_pod<std::uint32_t>(is);
    if (version != VERSION) throw std::runtime_error("serialize: unsupported scaler version");

    scaler.mean   = read_vector(is);
    scaler.stddev = read_vector(is);

    if (scaler.mean.size() != scaler.stddev.size()) {
        throw std::runtime_error("serialize: scaler mean/std length mismatch");
    }
}
