#include <cstdint>
#include <cstdio>

#if defined(_MSC_VER)
#define TP_NOINLINE __declspec(noinline)
#else
#define TP_NOINLINE __attribute__((noinline))
#endif

struct Vec3 {
    float x;
    float y;
    float z;
};

struct Weapon {
    uint32_t weapon_id;
    float base_damage;
    uint32_t ammo;
    uint8_t is_heavy;
};

struct Inventory {
    uint32_t capacity;
    uint32_t item_count;
    Weapon* equipped;
    uint64_t gold;
};

struct Player {
    uint32_t id;
    Vec3 pos;
    uint32_t flags;
    float health;
    float max_health;
    uint8_t is_dead;
    Inventory* inventory;
};

class Entity {
public:
    uint32_t entity_id;
    float armor;

    virtual ~Entity() = default;

    TP_NOINLINE virtual void tick(float dt) {
        armor += dt * 0.5f;
    }

    TP_NOINLINE virtual void take_damage(float dmg) {
        armor -= dmg;
        if (armor < 0.0f) {
            armor = 0.0f;
        }
    }
};

class BossEntity final : public Entity {
public:
    float rage;

    TP_NOINLINE void tick(float dt) override {
        armor += dt;
        rage += dt * 2.0f;
    }

    TP_NOINLINE void take_damage(float dmg) override {
        armor -= dmg * 0.5f;
        rage += dmg;
    }
};

TP_NOINLINE void play_sound_cue(const char* cue) {
    std::printf("[sfx] %s\n", cue);
}

TP_NOINLINE void apply_damage(Player* player, float damage) {
    float next_health = player->health - damage;
    player->health = next_health;
    if (next_health <= 0.0f) {
        player->is_dead = 1;
        play_sound_cue("player_death_sfx");
    }
}

TP_NOINLINE void heal_player(Player* player, float amount) {
    float next_health = player->health + amount;
    if (next_health > player->max_health) {
        next_health = player->max_health;
    }
    player->health = next_health;
    if (player->health > 0.0f) {
        player->is_dead = 0;
    }
}

TP_NOINLINE void equip_weapon(Player* player, Weapon* weapon) {
    Inventory* inv = player->inventory;
    if (!inv || !weapon) {
        return;
    }
    inv->equipped = weapon;
    inv->item_count += 1;
    if (weapon->ammo > 0) {
        play_sound_cue("equipped_weapon");
    }
}

TP_NOINLINE void update_position(Player* player, float dx, float dy, float dz) {
    player->pos.x += dx;
    player->pos.y += dy;
    player->pos.z += dz;
}

TP_NOINLINE void step_entity(Entity* entity, float dt) {
    entity->tick(dt);
    entity->take_damage(1.5f);
}

struct OpaquePair {
    uint64_t a;
    uint32_t b;
    uint32_t c;
};

TP_NOINLINE uint64_t mystery_combine(const OpaquePair* p, uint32_t k) {
    return (p->a ^ (static_cast<uint64_t>(p->b) << 16)) + static_cast<uint64_t>(p->c + k);
}

TP_NOINLINE uint32_t combat_round(Player* player, Weapon* weapon, Entity* boss, const OpaquePair* op) {
    update_position(player, 1.0f, 0.0f, -0.5f);
    equip_weapon(player, weapon);
    apply_damage(player, weapon->base_damage);
    heal_player(player, 5.0f);
    step_entity(boss, 0.25f);
    return static_cast<uint32_t>(mystery_combine(op, player->id)) + player->inventory->equipped->ammo;
}

int main() {
    Weapon sword{42, 35.0f, 10, 1};
    Inventory inv{16, 1, nullptr, 500};
    Player hero{7, {0.0f, 1.0f, 2.0f}, 0x3, 100.0f, 100.0f, 0, &inv};
    BossEntity boss;
    boss.entity_id = 99;
    boss.armor = 50.0f;
    boss.rage = 0.0f;
    OpaquePair pair{0x123456789abcdef0ULL, 11, 22};
    uint32_t score = combat_round(&hero, &sword, &boss, &pair);
    std::printf("score=%u health=%.1f dead=%u\n", score, hero.health, hero.is_dead);
    return 0;
}
